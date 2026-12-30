"""Exact rank-one moment cuts for a normalized quadratic LP relaxation.

For a bag B of normalized coordinates, every genuine lifted point satisfies
M_B=[1;z_B][1;z_B]^T >= 0. Consequently v^T M_B v >= 0 for *any* real vector
v. A numerical negative eigenvector only proposes v; its stored entries are
interpreted as exact rationals when constructing the valid linear inequality.

Adding finitely many such inequalities gives a PSD outer approximation. It is
not a full SDP solve, a proof of SDP optimality, or a recovery algorithm. Final
objective bounds still require the exact LP verifier in poly_dual.
"""
from fractions import Fraction
import math
import operator

import numpy as np

from .poly_dual import exact_rational, encode_rational


SCHEMA = 'risley.rank_one_moment_cut.v1'


def _bag(lp, bag):
    indices = []
    for index in bag:
        if isinstance(index, bool):
            raise ValueError('Boolean moment-bag index')
        try:
            index = operator.index(index)
        except TypeError as error:
            raise ValueError('Moment bags require integer indices') from error
        if not 0 <= index < lp.original_variable_count:
            raise ValueError('Moment bag index outside original normalized coordinates')
        indices.append(index)
    if len(set(indices)) != len(indices):
        raise ValueError('Moment bags must not repeat coordinates')
    # Preserve the supplied order: vector entries correspond to that order.
    return tuple(indices)


def _product_index(lp, i, j):
    pair = (min(i,j), max(i,j))
    if pair not in lp.products:
        raise ValueError(f'Missing product {pair}; call add_moment_variables first')
    return lp.products[pair]


def add_moment_variables(lp, bags):
    """Append missing bag products and their valid box envelopes, in place.

    ``lp`` is a PolynomialLP whose original coordinates have proven bounds
    contained in [-1,1]. Added squares have [0,1] bounds; cross products have
    [-1,1] bounds. Added envelopes are the square tangents at -1,0,1/secant,
    or the four McCormick inequalities. No original coordinate is fixed.
    """
    canonical = [_bag(lp, bag) for bag in bags]
    for lower, upper in lp.bounds[:lp.original_variable_count]:
        lower, upper = exact_rational(lower), exact_rational(upper)
        if not -1 <= lower <= upper <= 1:
            raise ValueError('Moment coordinates must have proven bounds inside [-1,1]')
    before_variables, before_rows = len(lp.names), len(lp.ub_rows)
    missing = set()
    for bag in canonical:
        for offset, i in enumerate(bag):
            for j in bag[offset:]:
                pair = (min(i,j), max(i,j))
                if pair not in lp.products:
                    missing.add(pair)
    for i,j in sorted(missing):
        column = len(lp.names)
        lp.products[i,j] = column
        lp.names.append(f'product:{i}:{j}')
        lp.bounds.append((Fraction(0 if i==j else -1), Fraction(1)))
        if i==j:
            for tangent in (-1,0,1):
                lp.ub_rows.append({key:Fraction(value) for key,value in
                                   ((i,2*tangent),(column,-1)) if value})
                lp.ub_rhs.append(Fraction(tangent*tangent))
            lp.ub_rows.append({column:Fraction(1)})
            lp.ub_rhs.append(Fraction(1))
        else:
            for a,b,c in ((-1,-1,-1),(1,1,-1),(1,-1,1),(-1,1,1)):
                lp.ub_rows.append({i:Fraction(a), j:Fraction(b), column:Fraction(c)})
                lp.ub_rhs.append(Fraction(1))
    return dict(bags=[list(bag) for bag in canonical],
                added_variables=len(lp.names)-before_variables,
                added_inequalities=len(lp.ub_rows)-before_rows,
                total_variables=len(lp.names),
                scope='Shared pair variables and exact box envelopes for requested normalized bags')


def moment_matrix(lp, normalized_solution, bag):
    """Numeric moment matrix for separation; never a PSD certificate."""
    bag = _bag(lp, bag)
    values = np.asarray(normalized_solution, dtype=float)
    if values.shape != (len(lp.names),) or not np.isfinite(values).all():
        raise ValueError('Expected one finite proposal value per lifted LP variable')
    result = np.empty((len(bag)+1,len(bag)+1), dtype=float)
    result[0,0] = 1.
    for i,column in enumerate(bag):
        result[0,i+1] = result[i+1,0] = values[column]
        for j,other in enumerate(bag):
            result[i+1,j+1] = values[_product_index(lp,column,other)]
    return result


def exact_rank_one_cut(lp, bag, vector):
    """Return (row,rhs) for v^T M_B v>=0, represented by row*x<=rhs.

    The row has -2*v0*vi on z_i, -vi^2 on each square, and -2*vi*vj
    on each cross product. The exact right-hand side is v0^2. No eigenvalue
    sign, vector normalization, or floating-point PSD claim is required.
    """
    bag = _bag(lp, bag)
    vector = [exact_rational(value) for value in vector]
    if len(vector) != len(bag)+1:
        raise ValueError('A moment vector requires the constant entry plus one per bag coordinate')
    if not any(vector):
        raise ValueError('A zero vector contributes no moment cut')
    row = {}
    for offset,index in enumerate(bag):
        vi = vector[offset+1]
        row[index] = row.get(index,Fraction(0))-2*vector[0]*vi
        for other_offset in range(offset,len(bag)):
            other = bag[other_offset]
            column = _product_index(lp,index,other)
            coefficient = vi*vector[other_offset+1]*(1 if offset==other_offset else 2)
            row[column] = row.get(column,Fraction(0))-coefficient
    return {index:value for index,value in row.items() if value}, vector[0]*vector[0]


def _witness(bag, vector, row, rhs):
    return dict(schema=SCHEMA, bag=list(bag), vector=list(map(encode_rational,vector)),
                row=[[index,encode_rational(value)] for index,value in sorted(row.items())],
                rhs=encode_rational(rhs))


def replay_rank_one_cut(lp, witness):
    """Reconstruct a saved cut and compare its exact serialized coefficients."""
    if witness.get('schema') != SCHEMA:
        raise ValueError('Unknown rank-one moment-cut witness schema')
    row,rhs = exact_rank_one_cut(lp,witness['bag'],witness['vector'])
    expected = _witness(witness['bag'],witness['vector'],row,rhs)
    if expected != witness:
        raise ValueError('Moment-cut witness coefficients do not match its exact vector')
    return row,rhs


def separate_moment_cuts(lp, normalized_solution, bags, *, max_cuts=8,
                         max_cuts_per_bag=1, max_bags=None, negativity_tol=1e-9):
    """Propose at most max_cuts valid rational cuts from negative eigenvectors.

    Each proposed row is retained only if an exact rational evaluation shows
    that it cuts off the supplied LP proposal. Eigensolver signs affect which
    cuts are found, never their validity. Bags are processed in supplied order;
    max_bags and the cut caps make work explicit and bounded when desired.
    """
    for value in (max_cuts,max_cuts_per_bag):
        if isinstance(value,bool) or operator.index(value)<0:
            raise ValueError('Cut caps must be nonnegative integers')
    if max_bags is not None and (isinstance(max_bags,bool) or operator.index(max_bags)<0):
        raise ValueError('Bag cap must be a nonnegative integer')
    if not math.isfinite(negativity_tol) or negativity_tol<0:
        raise ValueError('Negativity tolerance must be finite and nonnegative')
    if max_cuts==0 or max_cuts_per_bag==0:
        return []
    values = list(normalized_solution)
    rational_values = [exact_rational(value) for value in values]
    cuts = []
    for bag_number,bag in enumerate(bags):
        if max_bags is not None and bag_number>=max_bags:
            break
        bag = _bag(lp,bag)
        matrix = moment_matrix(lp,values,bag)
        eigenvalues,eigenvectors = np.linalg.eigh(matrix)
        added = 0
        for index,eigenvalue in enumerate(eigenvalues):
            if eigenvalue>=-negativity_tol:
                break
            vector = [exact_rational(value) for value in eigenvectors[:,index]]
            row,rhs = exact_rank_one_cut(lp,bag,vector)
            violation = sum((coefficient*rational_values[column] for column,coefficient in row.items()),Fraction(0))-rhs
            if violation>0:
                cuts.append(dict(row=row,rhs=rhs,witness=_witness(bag,vector,row,rhs),
                                 proposed_eigenvalue=float(eigenvalue),
                                 exact_violation=encode_rational(violation)))
                added += 1
            if len(cuts)>=max_cuts:
                return cuts
            if added>=max_cuts_per_bag:
                break
    return cuts


def append_moment_cuts(lp, cuts):
    """Replay each rank-one proof before appending its exact inequality."""
    rows = []
    for cut in cuts:
        row,rhs = replay_rank_one_cut(lp,cut['witness'])
        if row != cut['row'] or rhs != cut['rhs']:
            raise ValueError('Cut payload differs from its exact rank-one witness')
        rows.append((row,rhs))
    for row,rhs in rows:
        lp.ub_rows.append(row)
        lp.ub_rhs.append(rhs)
    return len(rows)


def _row_key(row, rhs, equality):
    """Deduplicate scalar-equivalent rows without changing their stored values."""
    entries = sorted((index,exact_rational(value)) for index,value in row.items() if value)
    rhs = exact_rational(rhs)
    first = entries[0][1] if entries else rhs
    scale = (first if equality else abs(first)) if first else Fraction(1)
    return tuple((index,value/scale) for index,value in entries), rhs/scale


def add_linear_constraint_products(lp, bags, *, include_equalities=True,
                                   include_inequalities=True, max_new_rows=None):
    """Add valid degree-two products of existing normalized linear constraints.

    For a*z=b, append sum_i a_i*w_ij-b*z_j=0. For a*z<=b, append
    a*z +/- sum_i a_i*w_ij -/+ b*z_j<=b, using 1+/-z_j>=0 on [-1,1].
    A selected bag must contain the entire source-row support and coordinate j.
    Pair variables must already exist. The source rows are snapshotted before
    adding anything; this is one closure step, never recursive multiplication.

    Constant-only rows are skipped. Equivalent generated rows are deduplicated
    across bags and existing rows. max_new_rows optionally caps total additions.
    """
    canonical = [_bag(lp,bag) for bag in bags]
    bag_sets = [set(bag) for bag in canonical]
    n = lp.original_variable_count
    for lower,upper in lp.bounds[:n]:
        if not -1 <= exact_rational(lower) <= exact_rational(upper) <= 1:
            raise ValueError('RLT multipliers require normalized bounds inside [-1,1]')
    if max_new_rows is not None and (isinstance(max_new_rows,bool) or operator.index(max_new_rows)<0):
        raise ValueError('Row cap must be a nonnegative integer')
    original_eq = [(dict(row),exact_rational(rhs)) for row,rhs in zip(lp.eq_rows,lp.eq_rhs)]
    original_ub = [(dict(row),exact_rational(rhs)) for row,rhs in zip(lp.ub_rows,lp.ub_rhs)]
    known_eq = {_row_key(row,rhs,True) for row,rhs in original_eq}
    known_ub = {_row_key(row,rhs,False) for row,rhs in original_ub}
    before_eq,before_ub = len(lp.eq_rows),len(lp.ub_rows)
    provenance = []
    capped = False

    def summary():
        return dict(added_equalities=len(lp.eq_rows)-before_eq,
                    added_inequalities=len(lp.ub_rows)-before_ub,
                    capped=capped, generated=provenance,
                    scope='One exact degree-two closure step on snapshotted linear rows')

    for kind,sources,enabled in (('eq',original_eq,include_equalities),
                                 ('ub',original_ub,include_inequalities)):
        if not enabled:
            continue
        for source_index,(source,rhs) in enumerate(sources):
            source = {index:exact_rational(value) for index,value in source.items() if value}
            if not source or any(index>=n or index<0 for index in source):
                continue
            support = set(source)
            coordinates = sorted({index for bag in bag_sets if support<=bag for index in bag})
            for j in coordinates:
                for sign in ((0,) if kind=='eq' else (-1,1)):
                    row = {} if kind=='eq' else dict(source)
                    factor = 1 if kind=='eq' else sign
                    for i,coefficient in source.items():
                        column = _product_index(lp,i,j)
                        row[column] = row.get(column,Fraction(0))+factor*coefficient
                    row[j] = row.get(j,Fraction(0))-factor*rhs
                    row = {index:value for index,value in row.items() if value}
                    target_rhs = Fraction(0) if kind=='eq' else rhs
                    key = _row_key(row,target_rhs,kind=='eq')
                    known = known_eq if kind=='eq' else known_ub
                    if key in known:
                        continue
                    if max_new_rows is not None and len(provenance)>=max_new_rows:
                        capped = True
                        return summary()
                    if kind=='eq':
                        row_index = len(lp.eq_rows)
                        lp.eq_rows.append(row); lp.eq_rhs.append(target_rhs)
                    else:
                        row_index = len(lp.ub_rows)
                        lp.ub_rows.append(row); lp.ub_rhs.append(target_rhs)
                    known.add(key)
                    provenance.append(dict(source_kind=kind, source_index=source_index,
                                           coordinate=j, multiplier_sign=sign,
                                           added_row_index=row_index))
    return summary()


def add_linear_equality_products(lp, bags, *, max_new_rows=None):
    """Compatibility wrapper for equality-ideal products only."""
    return add_linear_constraint_products(lp,bags,include_inequalities=False,
                                          max_new_rows=max_new_rows)
