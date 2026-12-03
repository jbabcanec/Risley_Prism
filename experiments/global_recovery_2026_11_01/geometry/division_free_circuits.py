"""Observation-bound consequences eliminating all four affine coordinates.

For any five rows F=beta+A*z, cofactor lambda satisfies lambda^T A=0.
Every record-compatible system therefore obeys
  |lambda^T(y-beta)| <= eta*sum(abs(lambda)).
The identity holds at singular minors too. No division, invertibility,
generating parameter, numerical rank decision, or local box is used.

The constraints are necessary outer cuts, not a sufficient feasibility
description. They retain the original graph; UNSAT is useful, SAT is not a
physical witness. Quadratic lifting makes the cuts usable by the existing
verified LP/propagation machinery.
"""
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations

from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.output_geometry_bridge_2026_09_27 import (
    _fingerprint, _source_cell, _output_port, _range)


AFFINE = (12, 13, 16, 17)


def _exact(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise ValueError('Use exact integer/Fraction observations and allowance')
    return F(value)


def determinant(matrix):
    """Small exact sparse-polynomial determinant; no divisions."""
    if not matrix:
        return P.constant(1)
    if any(len(row) != len(matrix) for row in matrix):
        raise ValueError('Square matrix required')
    result = P.constant(0)
    for j, value in enumerate(matrix[0]):
        if value.terms:
            minor = tuple(tuple(row[k] for k in range(len(matrix)) if k != j)
                          for row in matrix[1:])
            result += (-1 if j % 2 else 1)*value*determinant(minor)
    return result


def build_circuit_cuts(graph, observations, eta, *, circuits, bounds=None,
                       max_circuits=8, max_rational_bits=16384):
    """Add globally valid cuts on a previously valid whole source cell.

    ``observations`` maps (axis,sample) to exact rational recorded values.
    ``circuits`` selects five distinct rows each. Source observation bands
    must ALSO be supplied to the consuming contractor; this extension does
    not pretend to establish their compatibility.
    """
    eta = _exact(eta)
    if eta < 0:
        raise ValueError('Nonnegative allowance required')
    data = {tuple(key): _exact(value) for key, value in observations.items()}
    selected = tuple(tuple(tuple(key) for key in rows) for rows in circuits)
    if not selected or len(selected) > max_circuits:
        raise ValueError('Nonempty bounded circuit selection required')
    if any(len(rows) != 5 or len(set(rows)) != 5 for rows in selected):
        raise ValueError('Every circuit needs five distinct observation rows')
    cell = _source_cell(graph, bounds)
    constraints = {c.label:c for c in tuple(graph.equalities)+tuple(graph.inequalities)}
    index = {name:j for j,name in enumerate(graph.variable_names)}
    keys = set(key for rows in selected for key in rows)
    if any(len(key) != 2 or any(type(i) is not int for i in key)
           or key[0] not in (0,1) or not 0 <= key[1] < graph.n_samples
           or key not in data for key in keys):
        raise ValueError('Circuits must reference supplied valid axis/sample rows')
    ports = {key:_output_port(graph,*key,index,constraints) for key in keys}
    source_hash = _fingerprint(graph)
    result = deepcopy(graph)
    result.rational_bounds = dict(enumerate(cell))
    products, counter, identity_records = {}, 0, []

    def assign(poly):
        nonlocal counter
        name = f'dfc_{counter}'
        counter += 1
        if name in result.variable_names:
            raise ValueError('Circuit namespace already present')
        bound = _range(poly, result.rational_bounds, max_rational_bits)
        return result._assign_bounded(name, poly, bound)

    def monomial_product(monomial):
        if not monomial:
            return P.constant(1)
        if len(monomial) == 1:
            return P.variable(monomial[0])
        if monomial not in products:
            products[monomial] = assign(monomial_product(monomial[:-1])*P.variable(monomial[-1]))
        return products[monomial]

    def lift(poly):
        if not poly.terms:
            return P.constant(0)
        lifted = sum((coefficient*monomial_product(monomial)
                      for monomial,coefficient in poly.terms.items()), P.constant(0))
        return assign(lifted)

    for circuit_number, rows in enumerate(selected):
        matrix, beta, outputs = [], [], []
        for axis, sample in rows:
            port = ports[axis,sample]
            matrix.append((port['T'], port['J'],
                           port['K'] if axis == 0 else P.constant(0),
                           port['K'] if axis == 1 else P.constant(0)))
            beta.append(6*port['K']*P.variable(14+axis)+3*port['H'])
            outputs.append(port['Y'])
        lam = tuple((-1 if i % 2 else 1)*determinant(tuple(matrix[j] for j in range(5) if j != i))
                    for i in range(5))
        # These exact identities are the checker. Floating point never decides
        # whether a coefficient cancels or whether an anchor is nonsingular.
        for column in range(4):
            assert not sum((lam[i]*matrix[i][column] for i in range(5)), P.constant(0)).terms
        projected = sum((lam[i]*(data[rows[i]]-beta[i]) for i in range(5)), P.constant(0))
        original_errors = sum((lam[i]*(data[rows[i]]-outputs[i]) for i in range(5)), P.constant(0))
        physical_equations = sum((lam[i]*(outputs[i]-beta[i]-sum(
            (matrix[i][j]*P.variable(AFFINE[j]) for j in range(4)), P.constant(0)))
            for i in range(5)), P.constant(0))
        assert not (projected-original_errors-physical_equations).terms
        assert not set(projected.support).intersection(AFFINE)
        lifted_lam, magnitudes = tuple(map(lift, lam)), []
        for i, value in enumerate(lifted_lam):
            if not value.terms:
                magnitudes.append(P.constant(0))
                continue
            lo,hi = _range(value,result.rational_bounds,max_rational_bits)
            name = f'dfc_abs_{circuit_number}_{i}'
            absolute = result._variable(name)
            result._bound(absolute, 0, max(abs(lo),abs(hi)))
            result._equality(name+':square', absolute*absolute-value*value)
            result.inequalities.append(Constraint(name+':nonnegative',absolute,'ge'))
            magnitudes.append(absolute)
        residual = assign(sum((lifted_lam[i]*(data[rows[i]]-lift(beta[i]))
                               for i in range(5)), P.constant(0)))
        allowance = eta*sum(magnitudes,P.constant(0))
        result.inequalities.extend((
            Constraint(f'dfc_{circuit_number}:upper',allowance-residual,'ge'),
            Constraint(f'dfc_{circuit_number}:lower',allowance+residual,'ge')))
        identity_records.append(dict(rows=rows,cofactor_count=5,
            identically_zero_cofactors=sum(not p.terms for p in lam),
            four_columns_cancel_exactly=True, output_equations_replay_exactly=True,
            projected_expression_has_no_affine_coordinates=True))
    assert max(c.polynomial.degree for c in result.equalities+result.inequalities) <= 2
    assert _fingerprint(graph) == source_hash
    return dict(graph=result, source_fingerprint=source_hash,
        extended_fingerprint=_fingerprint(result), source_cell=cell,
        circuits=selected, observations=data, eta=eta, exact_identity_checks=identity_records,
        added_variables=len(result.variable_names)-len(graph.variable_names),
        added_equalities=len(result.equalities)-len(graph.equalities),
        added_inequalities=len(result.inequalities)-len(graph.inequalities),
        preserves_rank_degeneracy=True, physical_parameters_fixed=0,
        all_original_constraints_retained=True, all_affine_coordinates_eliminated_from_cuts=True,
        optical_existence_proved=False, whole_prior_exclusion_proved=False)


def verify_circuit_cuts(graph, proof):
    """Replay construction against source, record, cell and allowance."""
    try:
        if _fingerprint(graph) != proof['source_fingerprint']:
            return False
        expected = build_circuit_cuts(graph,proof['observations'],proof['eta'],
            circuits=proof['circuits'],bounds=proof['source_cell'],
            max_circuits=len(proof['circuits']))
        return (_fingerprint(proof['graph']) == expected['extended_fingerprint']
                == proof['extended_fingerprint'])
    except (ValueError,KeyError,IndexError,TypeError,AttributeError,ArithmeticError):
        return False
