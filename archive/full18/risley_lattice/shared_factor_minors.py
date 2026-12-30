"""Exact shared-factor identities strengthening an existing polynomial LP.

If the original product table defines p=u*v and q=u*w, every genuine
polynomial lift satisfies p*w=q*v.  We add this quadratic identity through
second-layer products and exact McCormick envelopes.  No factor is inferred
from a variable name, no division occurs, and zero factors remain allowed.

The theorem concerns genuine product lifts inside the supplied finite box.
Authentication of that box and the original optical outer relaxation belongs
to its compiler.  An LP solution is not promoted to a physical system, and
no useful coordinate contraction or recovery follows from this extension
alone.  In particular an isolated boxed product star already has an exact
McCormick convex hull; other constraints are needed for improvement.
"""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
import operator
from pathlib import Path

from .poly_dual import exact_rational


SCHEMA = 'exact_shared_factor_minor_closure.v1'


def _index(value, size):
    if isinstance(value, bool):
        raise ValueError('Boolean coordinate index')
    try:
        index = operator.index(value)
    except TypeError as exc:
        raise ValueError('Integer coordinate index required') from exc
    if not 0 <= index < size:
        raise ValueError('Coordinate index outside the original product domain')
    return index


def _pair(value):
    q = exact_rational(value)
    return [q.numerator, q.denominator]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _row(row, dimension):
    out = {}
    for key, value in row.items():
        index = _index(key, dimension)
        q = exact_rational(value)
        if q:
            out[index] = q
    return out


def _wire_row(row):
    return [[i, _pair(q)] for i,q in sorted(row.items())]


def lp_fingerprint(lp):
    """Bind the complete current LP, normalization, and product semantics."""
    dimension = len(lp.names)
    if (any(not isinstance(name,str) for name in lp.names) or
            len(set(lp.names)) != dimension or len(lp.bounds) != dimension):
        raise ValueError('Distinct names and one finite box per LP column required')
    if type(lp.original_variable_count) is not int or not 1 <= lp.original_variable_count <= dimension:
        raise ValueError('Positive original variable count required')
    n = lp.original_variable_count
    if len(lp.centers) != n or len(lp.scales) != n:
        raise ValueError('Original normalization dimensions differ')
    bounds = [tuple(map(exact_rational, pair)) for pair in lp.bounds]
    if any(len(pair) != 2 or pair[0] > pair[1] for pair in bounds):
        raise ValueError('Ordered finite LP boxes required')
    if any(not -1 <= lo <= hi <= 1 for lo,hi in bounds[:n]):
        raise ValueError('Original coordinates must have normalized boxes inside [-1,1]')
    if any(exact_rational(s) <= 0 for s in lp.scales):
        raise ValueError('Strictly positive normalization scales required')
    products = []
    seen_columns = set()
    for key, column in lp.products.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError('Canonical original product pairs required')
        i,j = (_index(k,n) for k in key)
        column = _index(column,dimension)
        if i > j or column < n or column in seen_columns:
            raise ValueError('Distinct canonical product columns required')
        seen_columns.add(column)
        lo,hi = bounds[column]
        if not (0 if i == j else -1) <= lo <= hi <= 1:
            raise ValueError('Product box leaves its normalized universal range')
        products.append([i,j,column])
    families = []
    for rows,rhs in ((lp.eq_rows,lp.eq_rhs),(lp.ub_rows,lp.ub_rhs)):
        if len(rows) != len(rhs):
            raise ValueError('LP row and right-hand-side counts differ')
        families.append([[_wire_row(_row(row,dimension)),_pair(value)]
                         for row,value in zip(rows,rhs)])
    return _digest(dict(names=lp.names, bounds=[[ _pair(lo),_pair(hi)] for lo,hi in bounds],
        original_variable_count=n, centers=list(map(_pair,lp.centers)),
        scales=list(map(_pair,lp.scales)), products=sorted(products),
        equalities=families[0], inequalities=families[1],
        relaxed_strict_guards=lp.relaxed_strict_guards,
        omitted_nonzero_guards=lp.omitted_nonzero_guards))


def _append_row(lp, row, rhs, *, equality=False):
    row = {i:exact_rational(q) for i,q in row.items() if q}
    if equality:
        lp.eq_rows.append(row); lp.eq_rhs.append(exact_rational(rhs))
    else:
        lp.ub_rows.append(row); lp.ub_rhs.append(exact_rational(rhs))


def _add_product(lp, i, j, table, definitions):
    key = tuple(sorted((i,j)))
    if key in table:
        return table[key]
    i,j = key
    li,ui = map(exact_rational,lp.bounds[i])
    lj,uj = map(exact_rational,lp.bounds[j])
    corners = (li*lj,li*uj,ui*lj,ui*uj)
    lo,hi = min(corners),max(corners)
    if i == j and li <= 0 <= ui:
        lo = F(0)
    column = len(lp.names)
    name = f'minor_product:{i}:{j}'
    if name in lp.names:
        raise ValueError('Shared-factor closure namespace already exists')
    lp.names.append(name); lp.bounds.append((lo,hi)); table[key] = column
    first_row = len(lp.ub_rows)
    if i == j:
        for t in (li,(li+ui)/2,ui):
            _append_row(lp,{i:2*t,column:-1},t*t)
        _append_row(lp,{column:1,i:-(li+ui)},-li*ui)
    else:
        for row,rhs in (({i:lj,j:li,column:-1},li*lj),
                        ({i:uj,j:ui,column:-1},ui*uj),
                        ({column:1,i:-lj,j:-ui},-ui*lj),
                        ({column:1,i:-uj,j:-li},-li*uj)):
            _append_row(lp,row,rhs)
    definitions.append(dict(column=column, factors=[i,j],
        factor_boxes_exact=[[_pair(li),_pair(ui)],[_pair(lj),_pair(uj)]],
        product_box_exact=[_pair(lo),_pair(hi)], envelope_rows=list(range(first_row,len(lp.ub_rows)))))
    return column


def add_shared_factor_minors(lp, *, factors=None, anchors_per_factor=3, max_new_rows=None):
    """Append fixed stars of valid minors, mutating only the supplied LP.

    ``factors`` selects original normalized coordinates, by index.  None uses
    every actual factor in ``lp.products``.  Partners and their product columns
    come exclusively from that table.  Up to three evenly spaced sorted
    partners are anchors by default; no observation, fit, or optimizer chooses
    them.  ``max_new_rows`` caps minor equalities, not envelope rows.

    Original columns, rows, product definitions and normalization are retained.
    New product definitions are separate because ``lp.products`` has the fixed
    meaning of products of original normalized graph coordinates.
    """
    before = lp_fingerprint(lp)
    if type(anchors_per_factor) is not int or anchors_per_factor < 1:
        raise ValueError('Positive integer anchor count required')
    if max_new_rows is not None and (type(max_new_rows) is not int or max_new_rows < 0):
        raise ValueError('Nonnegative integer minor-row cap required')
    n = lp.original_variable_count
    adjacency = {}
    for (i,j),column in lp.products.items():
        adjacency.setdefault(i,{})[j] = column
        adjacency.setdefault(j,{})[i] = column
    selected = sorted(adjacency) if factors is None else [_index(v,n) for v in factors]
    if len(set(selected)) != len(selected):
        raise ValueError('Repeated factor selection')
    selected = sorted(selected)
    first_dimension, first_eq, first_ub = len(lp.names),len(lp.eq_rows),len(lp.ub_rows)
    table, definitions, minors, stars = {}, [], [], []
    # Prepare every identity before mutating, including deterministic cap order.
    planned = []
    for factor in selected:
        partners = sorted(adjacency.get(factor,{}))
        if len(partners) < 2:
            continue
        count = min(anchors_per_factor,len(partners))
        anchors = ([partners[0]] if count == 1 else
                   [partners[k*(len(partners)-1)//(count-1)] for k in range(count)])
        pairs = sorted({tuple(sorted((anchor,other))) for anchor in anchors
                        for other in partners if other != anchor})
        stars.append(dict(factor=factor,partners=partners,anchors=anchors))
        planned.extend((factor,left,right,adjacency[factor][left],adjacency[factor][right])
                       for left,right in pairs)
    capped = max_new_rows is not None and len(planned) > max_new_rows
    if max_new_rows is not None:
        planned = planned[:max_new_rows]
    # Reject pre-existing closure columns before any mutation.
    if any(name.startswith('minor_product:') for name in lp.names):
        raise ValueError('Apply one closure to a base LP; use fresh replay for another policy')
    for factor,left,right,p,q in planned:
        pw = _add_product(lp,p,right,table,definitions)
        qv = _add_product(lp,q,left,table,definitions)
        row = {pw:F(1),qv:F(-1)}
        row_index = len(lp.eq_rows)
        _append_row(lp,row,0,equality=True)
        minors.append(dict(factor=factor,partners=[left,right],
            original_product_columns=[p,q], second_product_columns=[pw,qv],
            equality_row=row_index,
            identity='(u*v)*w - (u*w)*v = 0'))
    return dict(schema=SCHEMA,base_lp_sha256=before,extended_lp_sha256=lp_fingerprint(lp),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        policy=dict(factors=selected,anchors_per_factor=anchors_per_factor,max_new_rows=max_new_rows),
        stars=stars,minor_equalities=minors,second_layer_products=definitions,capped=capped,
        added_variables=len(lp.names)-first_dimension,added_equalities=len(lp.eq_rows)-first_eq,
        added_inequalities=len(lp.ub_rows)-first_ub,
        original_columns_and_constraints_retained=True,original_product_table_unchanged=True,
        genuine_product_lifts_preserved=True,zero_shared_factors_retained=True,
        prior_or_optical_outer_model_authenticated=False,
        physical_feasibility_or_recovery_proved=False,solver_calls=0,
        scope='Necessary algebraic constraints on genuine product lifts of the supplied outer model')


def verify_shared_factor_minors(base_lp, extended_lp, certificate):
    """Rebuild from the complete base LP; reject changed definitions or rows."""
    if not isinstance(certificate,dict) or certificate.get('schema') != SCHEMA:
        raise ValueError('Unsupported shared-factor minor certificate')
    rebuilt = deepcopy(base_lp)
    policy = certificate.get('policy',{})
    fresh = add_shared_factor_minors(rebuilt,**policy)
    if fresh != certificate or lp_fingerprint(rebuilt) != lp_fingerprint(extended_lp):
        raise ValueError('Shared-factor minor certificate differs from exact reconstruction')
    return dict(verified=True,base_lp_sha256=fresh['base_lp_sha256'],
                extended_lp_sha256=fresh['extended_lp_sha256'])


def extend_genuine_lift(base_values, certificate):
    """Evaluate only the new product definitions on an exact base lifted point."""
    values = list(map(exact_rational,base_values))
    for definition in certificate['second_layer_products']:
        if definition['column'] != len(values):
            raise ValueError('Product extension does not match the base dimension')
        i,j = definition['factors']
        values.append(values[i]*values[j])
    return values
