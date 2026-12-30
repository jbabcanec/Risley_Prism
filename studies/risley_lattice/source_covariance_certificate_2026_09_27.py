"""Exact shared-source covariance certificates for generic expression DAGs.

The source domain is retained verbatim. All moment products, Schur
denominator clearing and scalar principal minors are collected before any
interval enclosure. No optical model or data is constructed in this module.
"""
from fractions import Fraction as F
from itertools import permutations

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import cofactor_expression_2026_09_27 as polynomial
from . import smooth_dag_taylor_2026_09_27 as smooth
from .poly_dual import exact_rational as q

SCHEMA = 'risley.source_covariance_certificate.v1'
IDENTITY = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
PREFIX = 'source_covariance:'


def _determinant(engine, matrix):
    n = len(matrix)
    result = {}
    for perm in permutations(range(n)):
        sign = (-1)**sum(perm[i] > perm[j] for i in range(n) for j in range(i+1, n))
        term = engine.constant(sign)
        for i, j in enumerate(perm):
            term = engine.multiply(term, matrix[i][j])
        result = engine.add(result, term)
    return result


def _rational_determinant(matrix):
    return sum(((-1)**sum(p[i] > p[j] for i in range(3) for j in range(i+1, 3))
                * matrix[0][p[0]] * matrix[1][p[1]] * matrix[2][p[2]]
                for p in permutations(range(3))), F(0))


def _context(dag, sample_outputs, margin, lipschitz_bound, congruence, sample_weights):
    source = arithmetic._normalize_dag(dag)
    declared = dict(source.outputs)
    samples = tuple((tuple(u), S, tuple(r)) for u, S, r in sample_outputs)
    if not samples or any(len(u) != 3 or len(r) != 3 for u, S, r in samples):
        raise ValueError('At least one aligned three-column sample is required')
    if any(not isinstance(name, str) or name not in declared
           for u, S, r in samples for name in u + (S,) + r):
        raise ValueError('Each sample must select actual named source outputs')
    if any(name.startswith(PREFIX) for name in declared):
        raise ValueError('Reserved covariance output namespace is already present')
    m = q(margin)
    L = None if lipschitz_bound is None else q(lipschitz_bound)
    if m <= 0 or (L is not None and L < m):
        raise ValueError('Positive margin and optional Lipschitz bound at least margin required')
    P = tuple(tuple(map(q, row)) for row in congruence)
    if len(P) != 3 or any(len(row) != 3 for row in P) or _rational_determinant(P) == 0:
        raise ValueError('Fixed nonsingular rational three-by-three congruence required')
    weights = ((F(1, len(samples)),)*len(samples) if sample_weights is None
               else tuple(map(q, sample_weights)))
    if len(weights) != len(samples) or any(w <= 0 for w in weights) or sum(weights) != 1:
        raise ValueError('Fixed positive rational averaging weights must sum to one')
    return source, dict(source_dag_fingerprint=arithmetic.dag_fingerprint(source),
        source_node_count=len(source.nodes), source_input_names=source.input_names,
        sample_outputs=samples, sample_weights=weights, margin=m,
        lipschitz_bound=L, congruence=P, clipping_endpoints=(0, 1),
        source_domain_required=True, response_column_semantics='r_j=kappa_j*u_j',
        source_derivative_identity_verified=False, optical_source_binding_verified=False)


def compile_covariance_program(dag, sample_outputs, *, margin,
        lipschitz_bound=None, congruence=IDENTITY, sample_weights=None,
        max_nodes=250000, max_terms=8192, max_source_terms=256,
        max_polynomial_operations=1000000, max_rational_bits=16384, max_degree=64):
    """Compile exact scalar tests for the two clipping endpoint matrices.

    The congruence conditions the proof only: the subtracted margin is m*mu*I
    BEFORE congruence, so the certified matrix norm remains the original one.
    Resource exhaustion never truncates a polynomial or returns a usable DAG.
    A source-polynomial expansion cap may preserve an exact node as an atom.
    """
    settings = polynomial._settings(max_nodes, max_terms, max_source_terms,
        max_polynomial_operations, max_rational_bits, max_degree)
    source, context = _context(dag, sample_outputs, margin, lipschitz_bound,
        congruence, sample_weights)
    meta = dict(schema=SCHEMA+'.program', context=context, settings=settings,
        source_domain_preserved=True, source_outputs_preserved=True,
        physical_existence_proved=False, actual_inverse_proved=False)
    engine = polynomial._PolynomialEngine(settings)
    try:
        if len(source.nodes) > max_nodes:
            raise polynomial._Limit('node_limit')
        emit = polynomial._Emitter(source.nodes, settings)
        declared = dict(source.outputs)
        required = [declared[name] for u, S, r in context['sample_outputs']
                    for name in u+(S,)+r]
        cache = engine.source_polynomials(source.nodes, required)
        mu = {}; a = [{} for _ in range(3)]; b = [{} for _ in range(3)]
        M = [[{} for _ in range(3)] for _ in range(3)]
        for (un, sn, rn), weight in zip(context['sample_outputs'], context['sample_weights']):
            u = tuple(cache[declared[name]] for name in un)
            r = tuple(cache[declared[name]] for name in rn)
            S = engine.scale(cache[declared[sn]], weight)
            mu = engine.add(mu, S)
            for i in range(3):
                Su = engine.multiply(S, u[i])
                a[i] = engine.add(a[i], Su)
                b[i] = engine.add(b[i], engine.multiply(S, r[i]))
                for j in range(3):
                    M[i][j] = engine.add(M[i][j], engine.multiply(Su, r[j]))
        polynomials = {'mu': mu}
        for i in range(3):
            polynomials[f'a:{i}'] = a[i]; polynomials[f'b:{i}'] = b[i]
            for j in range(3):
                polynomials[f'M:{i}:{j}'] = M[i][j]
        minor_names = []; norm_names = []; P = context['congruence']
        for lam in (0, 1):
            B = [[engine.add(engine.multiply(mu, M[i][j]),
                            engine.scale(engine.multiply(a[i], b[j]), -lam))
                  for j in range(3)] for i in range(3)]
            H = [[engine.scale(engine.add(B[i][j], B[j][i]), F(1, 2))
                  for j in range(3)] for i in range(3)]
            for i in range(3):
                for j in range(3):
                    polynomials[f'sym_cleared:{lam}:{i}:{j}'] = H[i][j]
            for i in range(3):
                H[i][i] = engine.add(H[i][i], engine.scale(mu, -context['margin']))
            C = [[{} for _ in range(3)] for _ in range(3)]
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        for ell in range(3):
                            coefficient = P[k][i]*P[ell][j]
                            if coefficient:
                                C[i][j] = engine.add(C[i][j], engine.scale(H[k][ell], coefficient))
                    polynomials[f'B:{lam}:{i}:{j}'] = B[i][j]
                    polynomials[f'congruent_shift:{lam}:{i}:{j}'] = C[i][j]
            for size in (1, 2, 3):
                name = f'minor:{lam}:{size}'
                minor_names.append(PREFIX+name)
                polynomials[name] = _determinant(engine, tuple(tuple(C[i][j] for j in range(size))
                                                               for i in range(size)))
            if context['lipschitz_bound'] is not None:
                norm = engine.scale(engine.multiply(mu, mu), context['lipschitz_bound']**2)
                for row in B:
                    for entry in row:
                        norm = engine.add(norm, engine.scale(engine.multiply(entry, entry), -1))
                name = f'norm_surplus:{lam}'; norm_names.append(PREFIX+name)
                polynomials[name] = norm
        # Selected S are collected as complete scalar expressions as well.
        S_names = []
        for k, (_, sn, _) in enumerate(context['sample_outputs']):
            name = f'S:{k}'; S_names.append(PREFIX+name)
            polynomials[name] = cache[declared[sn]]
        output_nodes = tuple((PREFIX+name, emit.polynomial(p)) for name, p in polynomials.items())
        compiled = arithmetic._normalize_dag(arithmetic.ExpressionDAG(tuple(emit.nodes),
            source.input_names, source.outputs+output_nodes))
        encode = lambda p: tuple((mon, coefficient) for mon, coefficient in sorted(p.items()))
        result = dict(meta, status='ready', reason=None, dag=compiled,
            dag_fingerprint=arithmetic.dag_fingerprint(compiled), node_count=len(compiled.nodes),
            polynomials={name: encode(p) for name, p in polynomials.items()},
            selected_output_names=(PREFIX+'mu',)+tuple(S_names)+tuple(minor_names)+tuple(norm_names),
            weight_output_names=tuple(S_names), minor_output_names=tuple(minor_names),
            norm_output_names=tuple(norm_names), source_atom_fallbacks=tuple(engine.fallbacks),
            polynomial_operations=engine.operations)
    except polynomial._Limit as error:
        result = dict(meta, status='unresolved', reason=str(error), dag=None,
            dag_fingerprint=None, node_count=None, polynomials=None,
            selected_output_names=(), weight_output_names=(), minor_output_names=(),
            norm_output_names=(), source_atom_fallbacks=tuple(engine.fallbacks),
            polynomial_operations=engine.operations)
    result['program_fingerprint'] = polynomial._hash(result)
    return result


def verify_covariance_program(dag, sample_outputs, program, *, margin,
        lipschitz_bound=None, congruence=IDENTITY, sample_weights=None):
    try:
        actual = compile_covariance_program(dag, sample_outputs, margin=margin,
            lipschitz_bound=lipschitz_bound, congruence=congruence,
            sample_weights=sample_weights, **program['settings'])
        return polynomial._hash(actual) == polynomial._hash(program)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
        return False


def certify_covariance(dag, inputs, sample_outputs, *, margin,
        lipschitz_bound=None, congruence=IDENTITY, sample_weights=None,
        compiled=None, center=None, bits=128, max_nodes=250000,
        max_operations=1000000, max_rational_bits=16384, max_jet_entries=2000000,
        corner_cuts=True, max_terms=8192, max_source_terms=256,
        max_polynomial_operations=1000000, max_degree=64):
    """Certify the actual collected scalar expressions on a whole input box.

    Ready describes completed enclosures, not feasibility or invertibility.
    Only strict positivity of all weights, mu and six leading minors proves
    the lower matrix bound. Optional nonnegative norm surpluses prove L.
    """
    settings = dict(bits=bits, max_nodes=max_nodes, max_operations=max_operations,
        max_rational_bits=max_rational_bits, max_jet_entries=max_jet_entries,
        corner_cuts=corner_cuts, max_terms=max_terms, max_source_terms=max_source_terms,
        max_polynomial_operations=max_polynomial_operations, max_degree=max_degree)
    result = dict(schema=SCHEMA, status='unresolved', verdict='unresolved', reason=None,
        settings=settings, compiled=None, taylor=None, intervals=None,
        whole_cell_matrix_lower_bound_proved=False, whole_cell_operator_upper_bound_proved=False,
        conditional_projected_contraction_proved=False, contraction=None,
        physical_existence_proved=False, actual_inverse_proved=False,
        source_derivative_identity_verified=False, optical_source_binding_verified=False,
        global_domain_coverage_verified=False, clipping_endpoints=(0, 1))
    try:
        actual = compile_covariance_program(dag, sample_outputs, margin=margin,
            lipschitz_bound=lipschitz_bound, congruence=congruence, sample_weights=sample_weights,
            max_nodes=max_nodes, max_terms=max_terms, max_source_terms=max_source_terms,
            max_polynomial_operations=max_polynomial_operations,
            max_rational_bits=max_rational_bits, max_degree=max_degree)
        if compiled is not None and polynomial._hash(compiled) != polynomial._hash(actual):
            raise ValueError('Compiled covariance program did not replay against actual source/context/caps')
        compiled = actual; result['compiled'] = compiled
        if compiled['status'] != 'ready':
            result['reason'] = 'compile:'+compiled['reason']; return result
        proof = smooth.enclose_taylor(compiled['dag'], inputs,
            output_names=compiled['selected_output_names'], center=center,
            bits=bits, max_nodes=max_nodes, max_operations=max_operations,
            max_rational_bits=max_rational_bits, max_jet_entries=max_jet_entries,
            corner_cuts=corner_cuts)
        result['taylor'] = proof
        if proof['status'] != 'ready':
            result['reason'] = 'taylor:'+proof['reason']; return result
        intervals = {name: proof['output_enclosures'][name]['intersection_interval']
                     for name in compiled['selected_output_names']}
        positive_names = (PREFIX+'mu',)+compiled['weight_output_names']+compiled['minor_output_names']
        positive = all(intervals[name][0] > 0 for name in positive_names)
        upper = bool(compiled['norm_output_names']) and all(intervals[name][0] >= 0
                                                for name in compiled['norm_output_names'])
        # Norm division also needs mu>0, independently of matrix positivity.
        upper = upper and intervals[PREFIX+'mu'][0] > 0
        result.update(status='ready', intervals=intervals,
            verdict='certified' if positive else 'unresolved',
            reason=None if positive else 'no_strict_weight_mean_or_principal_minor_margin',
            whole_cell_matrix_lower_bound_proved=positive,
            whole_cell_operator_upper_bound_proved=upper,
            conditional_projected_contraction_proved=positive and upper)
        if positive and upper:
            m = compiled['context']['margin']; L = compiled['context']['lipschitz_bound']
            result['contraction'] = dict(margin=m, lipschitz_bound=L,
                rational_step=m/(L*L), squared_factor_upper=1-m*m/(L*L),
                required_hypotheses=('actual_source_eliminated_Jacobian_is_this_matrix_almost_everywhere',
                    'clipped_source_map_is_Lipschitz', 'fixed_design_and_fixed_hardware_fiber',
                    'convex_wedge_domain_and_one_global_certificate_or_cover',
                    'Euclidean_projection_onto_that_domain'),
                compatible_fit_existence_proved=False)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as error:
        result.update(reason=str(error), whole_cell_matrix_lower_bound_proved=False,
            whole_cell_operator_upper_bound_proved=False, conditional_projected_contraction_proved=False,
            contraction=None)
    return result


def verify_covariance(dag, inputs, sample_outputs, certificate, *, margin,
        lipschitz_bound=None, congruence=IDENTITY, sample_weights=None, center=None, bits=None):
    """Replay caller-owned source, sample association, constants and input cell."""
    try:
        settings = certificate['settings']
        if bits is not None and (type(bits) is not int or settings['bits'] != bits):
            return False
        actual = certify_covariance(dag, inputs, sample_outputs, margin=margin,
            lipschitz_bound=lipschitz_bound, congruence=congruence,
            sample_weights=sample_weights, compiled=certificate['compiled'],
            center=center, **settings)
        return polynomial._hash(actual) == polynomial._hash(certificate)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
        return False
