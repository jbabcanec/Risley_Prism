"""Joint signed-row/common-slope proposals from abstract corner enclosures.

This module evaluates no optical model. Numerical optimization proposes
rational weights and slopes only; fresh exact algebra checks their bound.
Actual optical use requires source-bound combined-expression verification.
"""
from fractions import Fraction as F
from itertools import product
import math

from . import corner_profile_perspective_v14_2026_09_27 as single
from .partial_inner_minorant_v13_2026_09_27 import _q
from .center_expression_arithmetic_2026_09_27 import _digest

SCHEMA = 'risley.joint_corner_weights.v15'
BITS = single.BITS
ALPHA = single.ALPHA


def joint_corner_problem(context, affine_box, wedge_anchor, row_records):
    """Declare ordered (row_id, sixteen raw corner records) pairs.

    A selected subset of the full residual record is allowed. Every row
    must use the same original domain, anchor and canonical corner order.
    """
    items = tuple(row_records)
    if not items or len(items)>400:
        raise ValueError('One to400 selected scalar rows required')
    ids, rows = [], []
    for name, records in items:
        if type(name) is not str or not name or name in ids:
            raise ValueError('Distinct nonempty string row IDs required')
        row = single.corner_profile_problem(context, affine_box, wedge_anchor, records)
        ids.append(name); rows.append(row['records'])
    return dict(schema=SCHEMA+'.problem', context=row['context'],
        affine_box=row['affine_box'], wedge_anchor=row['wedge_anchor'],
        row_ids=tuple(ids), row_records=tuple(rows),
        enclosure_provenance_verified=False,
        anchor_sign_transport_premises_verified=False,
        optical_source_binding_verified=False, physical_existence_proved=False)


def _problem(problem):
    if len(problem['row_ids'])!=len(problem['row_records']):
        raise ValueError('Row IDs and record sets must align')
    fresh = joint_corner_problem(problem['context'], problem['affine_box'],
        problem['wedge_anchor'], tuple(zip(problem['row_ids'], problem['row_records'])))
    if fresh!=problem or _digest(fresh)!=_digest(problem):
        raise ValueError('Problem differs from fresh canonical declaration')
    return fresh


def _weights(values, count):
    weights = tuple(_q(v) for v in values)
    if len(weights)!=count or sum(abs(v) for v in weights)>1:
        raise ValueError('Aligned exact signed weights with L1 norm<=1 required')
    return weights


def _interval_sum(weights, intervals):
    return (sum(w*pair[0 if w>=0 else 1] for w,pair in zip(weights,intervals)),
            sum(w*pair[1 if w>=0 else 0] for w,pair in zip(weights,intervals)))


def combined_corner_problem(problem, row_weights):
    """Sound rowwise enclosure; cross-row dependence is not recovered here."""
    p = _problem(problem)
    weights = _weights(row_weights,len(p['row_ids']))
    records = []
    for c,bits in enumerate(BITS):
        source = tuple(row[c] for row in p['row_records'])
        records.append(dict(corner_bits=bits,
            base_value_interval=_interval_sum(weights,[r['base_value_interval'] for r in source]),
            base_gradient_intervals=tuple(_interval_sum(weights,
                [r['base_gradient_intervals'][i] for r in source]) for i in range(3)),
            half_second_remainder_interval=_interval_sum(weights,
                [r['half_second_remainder_interval'] for r in source])))
    return single.corner_profile_problem(p['context'],p['affine_box'],p['wedge_anchor'],records)


def certify_row_combination(problem, row_weights, common_slopes):
    """Rebuild all16 intercepts; no proposed LP intercept is accepted."""
    p = _problem(problem)
    weights = _weights(row_weights,len(p['row_ids']))
    slopes = single._slopes(common_slopes)
    combined = combined_corner_problem(p,weights)
    proof = single.certify_common_slopes(combined,slopes)
    out = dict(schema=SCHEMA+'.certificate',problem_sha256=_digest(p),
        proposal=dict(row_ids=p['row_ids'],row_weights=weights,common_slopes=slopes),
        row_weight_l1=sum(abs(v) for v in weights),
        combined_problem_sha256=_digest(combined),perspective_certificate=proof,
        profile_lower=proof['profile_lower'],status=proof['status'],
        all16_corner_algebra_checked=True,rowwise_interval_bound_only=True,
        enclosure_provenance_verified=False,optical_source_binding_verified=False,
        anchor_sign_transport_premises_verified=False,
        unconditional_optical_exclusion_proved=False,physical_existence_proved=False,
        exact_optimality_proved=False)
    out['certificate_sha256'] = _digest(out)
    return out


def verify_row_combination(problem, certificate):
    try:
        proposal=certificate['proposal']
        if tuple(proposal['row_ids'])!=tuple(problem['row_ids']):return False
        actual=certify_row_combination(problem,proposal['row_weights'],proposal['common_slopes'])
        return actual==certificate and _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):
        return False


def joint_perspective_lp(problem):
    """Exact LP: 55+2m variables,219 inequalities plus variable bounds.

    Variables: t, five v=t*a, z=t*c,48 corner errors, m positive and
    m negative scaled weights. Their sum is at most t. Only the weights
    and slopes, never an optimizer's objective/intercept, leave the LP.
    """
    p = _problem(problem)
    m = len(p['row_ids']); n = 55+2*m
    rows,rhs = [],[]
    def add(entries,bound=0):
        values=[F(0)]*n
        for index,value in entries:values[index]+=value
        rows.append(tuple(values));rhs.append(F(bound))
    w=p['context']['anchor_distance']*p['context']['sign_margin']/50
    for i in range(3):
        for sign in (-1,1):add(((0,1),(1+i,sign*ALPHA/w)),1)
    for sx,sy in product((-1,1),repeat=2):
        add(((0,1),(4,sx*ALPHA),(5,sy*ALPHA)),1)
    add([(0,-1)]+[(55+i,1) for i in range(2*m)])
    dx=tuple((lo-x0,hi-x0) for (lo,hi),x0 in
             zip(p['context']['inner_box'][:3],p['wedge_anchor']))
    for c in range(16):
        records=tuple(row[c] for row in p['row_records'])
        for i,deltas in enumerate(dx):
            for endpoint,delta in product((0,1),deltas):
                terms=[(7+3*c+i,1),(1+i,delta)]
                for r,record in enumerate(records):
                    G=record['base_gradient_intervals'][i]
                    terms.extend(((55+r,-delta*G[endpoint]),
                                  (55+m+r,delta*G[1-endpoint])))
                add(terms)
        terms=[(6,1)]
        terms += [(1+i,x) for i,x in enumerate(p['wedge_anchor'])]
        terms += [(4+i,x) for i,x in enumerate(records[0]['affine_corner'][2:])]
        terms += [(7+3*c+i,-1) for i in range(3)]
        for r,record in enumerate(records):
            V,Q=record['base_value_interval'],record['half_second_remainder_interval']
            terms.extend(((55+r,-V[0]-Q[0]),(55+m+r,V[1]+Q[1])))
        add(terms)
    B=p['context']['anchor_residual']+p['context']['outer_variation']
    objective=(B,)+p['context']['anchor_inner']+(F(1),)+(F(0),)*(48+2*m)
    return dict(rows=tuple(rows),rhs=tuple(rhs),objective=objective,
        objective_constant=-B,bounds=((F(0),F(1)),)+((None,None),)*54+((F(0),None),)*(2*m),
        row_ids=p['row_ids'],problem_sha256=_digest(p))


def propose_joint_weights(problem, *, max_denominator=1000000, time_limit=10):
    """Use numerical LP only as an untrusted proposal, with exact replay."""
    p=_problem(problem)
    if type(max_denominator) is not int or max_denominator<1:
        raise ValueError('Positive integer denominator cap required')
    if type(time_limit) not in (int,float) or not math.isfinite(time_limit) or time_limit<=0:
        raise ValueError('Positive finite time limit required')
    lp=joint_perspective_lp(p);m=len(p['row_ids'])
    weights=(F(0),)*m;slopes=(F(0),)*5;status=None;failure=None
    try:
        from scipy.optimize import linprog
        result=linprog([-float(v) for v in lp['objective']],
            A_ub=[[float(v) for v in row] for row in lp['rows']],
            b_ub=[float(v) for v in lp['rhs']],bounds=lp['bounds'],method='highs',
            options={'time_limit':time_limit})
        status=int(result.status)
        x=result.x
        if x is not None and len(x)==55+2*m and x[0]>0 and all(math.isfinite(v) for v in x):
            slopes=tuple(F(float(v/x[0])).limit_denominator(max_denominator) for v in x[1:6])
            weights=tuple(F(float((x[55+r]-x[55+m+r])/x[0])).limit_denominator(max_denominator)
                          for r in range(m))
            norm=sum(abs(v) for v in weights)
            if norm>1:weights=tuple(v/norm for v in weights)
    except (ImportError,ValueError,TypeError,AttributeError,IndexError,ArithmeticError,RuntimeError) as error:
        weights=(F(0),)*m;slopes=(F(0),)*5;failure=str(error)
    proof=certify_row_combination(p,weights,slopes)
    return dict(proposal=proof['proposal'],certificate=proof,numerical_status=status,
        numerical_failure=failure,exact_optimality_proved=False,
        optical_source_binding_verified=False)
