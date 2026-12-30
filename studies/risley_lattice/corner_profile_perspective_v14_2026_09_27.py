"""Exact verification of common-slope proposals from abstract corner jets.

All corner enclosures and anchor/transport premises are caller obligations.
No optical source or enclosure is evaluated or certified by this module.
"""
from fractions import Fraction as F
from itertools import product
import math

from .partial_inner_minorant_v13_2026_09_27 import _q, _pair
from .center_expression_arithmetic_2026_09_27 import _digest
from .seven_degree_outer_profile_v12_2026_09_27 import _context
from .seven_degree_profile_feedback_v12_2026_09_27 import global_minorant_profile_bound

SCHEMA = 'risley.corner_profile_perspective.v14'
ALPHA = F(8,3)
BITS = tuple(product((0,1),repeat=4))


def corner_profile_problem(context,affine_box,wedge_anchor,records):
    """Declare all16 abstract raw corner jet enclosures in fixed bit order.

    The four affine coordinates have order(distance,gap,source_x,source_y).
    The last two outer context coordinates must match distance/gap. Three
    inner wedges and two inner sources remain coupled in the anchor norm.
    """
    c = _context(context)
    box = tuple(_pair(pair) for pair in affine_box)
    anchor = tuple(_q(value) for value in wedge_anchor)
    if len(box)!=4 or len(anchor)!=3 or len(records)!=16:
        raise ValueError('Four affine intervals, three anchor values and all16 corners required')
    if box[:2]!=c['outer_box'][-2:] or box[2:]!=c['inner_box'][3:]:
        raise ValueError('Affine box must match original outer geometry and inner sources')
    if anchor!=c['anchor_inner'][:3]:
        raise ValueError('Common wedge anchor differs from feedback anchor')
    normalized = []
    for bits,record in zip(BITS,records):
        actual_bits = tuple(record['corner_bits'])
        if any(type(bit) is not int for bit in actual_bits) or actual_bits!=bits:
            raise ValueError('All16 corners must appear in canonical bit order, including singleton copies')
        gradients = tuple(_pair(pair) for pair in record['base_gradient_intervals'])
        if len(gradients)!=3:
            raise ValueError('Exactly three wedge gradient intervals required')
        normalized.append(dict(corner_bits=bits,
            affine_corner=tuple(pair[bit] for pair,bit in zip(box,bits)),
            base_value_interval=_pair(record['base_value_interval']),
            base_gradient_intervals=gradients,
            half_second_remainder_interval=_pair(record['half_second_remainder_interval'])))
    return dict(schema=SCHEMA+'.problem',context=c,affine_box=box,wedge_anchor=anchor,
        records=tuple(normalized),enclosure_provenance_verified=False,
        anchor_sign_transport_premises_verified=False,physical_existence_proved=False)


def _problem(problem):
    return corner_profile_problem(problem['context'],problem['affine_box'],
                                  problem['wedge_anchor'],problem['records'])


def _slopes(values):
    result = tuple(_q(value) for value in values)
    if len(result)!=5:
        raise ValueError('Five exact common slopes required')
    return result


def _dual(context,slopes):
    weight = context['anchor_distance']*context['sign_margin']/50
    return max(max(abs(value)/weight for value in slopes[:3]),
               sum(abs(value) for value in slopes[3:]))


def certify_perspective(problem,scale,scaled_slopes):
    """Reconstruct a feasible scaled intercept from actual abstract records.

    Feasibility is exact. A claimed optimizer intercept is never accepted.
    The result is conditional on every input enclosure and anchor premise.
    """
    p = _problem(problem)
    if p!=problem or _digest(p)!=_digest(problem):
        raise ValueError('Problem declaration differs from fresh canonical replay')
    tau,v = _q(scale),_slopes(scaled_slopes)
    if not 0<tau<=1 or tau+ALPHA*_dual(p['context'],v)>1:
        raise ValueError('Positive perspective scale and exact weighted-norm feasibility required')
    displacement = tuple((lo-x0,hi-x0) for (lo,hi),x0 in
                         zip(p['context']['inner_box'][:3],p['wedge_anchor']))
    corner_bounds = []
    for rec in p['records']:
        errors = tuple(min((tau*g-a)*delta for g in G for delta in dx)
                       for G,a,dx in zip(rec['base_gradient_intervals'],v[:3],displacement))
        cap = tau*(rec['base_value_interval'][0]+rec['half_second_remainder_interval'][0])
        cap += sum(errors)
        cap -= sum(a*x for a,x in zip(v[:3],p['wedge_anchor']))
        cap -= sum(a*x for a,x in zip(v[3:],rec['affine_corner'][2:]))
        corner_bounds.append(dict(corner_bits=rec['corner_bits'],slope_error_lower=errors,
                                  scaled_intercept_upper=cap))
    z = min(rec['scaled_intercept_upper'] for rec in corner_bounds)
    a,constant = tuple(value/tau for value in v),z/tau
    feedback = global_minorant_profile_bound(p['context'],a,constant)
    B = p['context']['anchor_residual']+p['context']['outer_variation']
    lower = z+sum(value*x for value,x in zip(v,p['context']['anchor_inner']))-(1-tau)*B
    if feedback['profile_lower']<max(F(0),lower):
        raise ArithmeticError('Perspective consequence exceeds exact unscaled feedback')
    out = dict(schema=SCHEMA+'.certificate',problem_sha256=_digest(p),scale=tau,
        scaled_slopes=v,scaled_intercept=z,corner_bounds=tuple(corner_bounds),
        common_slopes=a,common_intercept=constant,perspective_lower=lower,
        feedback=feedback,profile_lower=feedback['profile_lower'],status=feedback['status'],
        all16_corner_algebra_checked=True,enclosure_provenance_verified=False,
        anchor_sign_transport_premises_verified=False,unconditional_optical_exclusion_proved=False,
        physical_existence_proved=False,outer_identifiability_proved=False)
    out['certificate_sha256'] = _digest(out)
    return out


def certify_common_slopes(problem,slopes):
    p = _problem(problem)
    a = _slopes(slopes)
    tau = 1/(1+ALPHA*_dual(p['context'],a))
    return certify_perspective(problem,tau,tuple(tau*value for value in a))


def verify_perspective(problem,certificate):
    try:
        actual = certify_perspective(problem,certificate['scale'],certificate['scaled_slopes'])
        return actual==certificate and _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):
        return False


def perspective_lp(problem):
    """Exact linear formulation, with auxiliary signed gradient-error terms.

    Variable order: scale, five scaled slopes, scaled intercept, 16x3 errors.
    The objective includes the constant -(rho+E). No optimality is inferred
    from a numerical solver status.
    """
    p = _problem(problem)
    if p!=problem or _digest(p)!=_digest(problem):
        raise ValueError('Changed problem declaration')
    n = 7+16*3
    rows,rhs = [],[]
    def row(entries,bound=0):
        values = [F(0)]*n
        for index,value in entries:
            values[index] += value
        rows.append(tuple(values));rhs.append(F(bound))
    w = p['context']['anchor_distance']*p['context']['sign_margin']/50
    for i in range(3):
        for sign in (-1,1):
            row(((0,1),(1+i,sign*ALPHA/w)),1)
    for sx,sy in product((-1,1),repeat=2):
        row(((0,1),(4,sx*ALPHA),(5,sy*ALPHA)),1)
    dx = tuple((lo-x0,hi-x0) for (lo,hi),x0 in
               zip(p['context']['inner_box'][:3],p['wedge_anchor']))
    for c,rec in enumerate(p['records']):
        for i,(G,deltas) in enumerate(zip(rec['base_gradient_intervals'],dx)):
            for g,delta in product(G,deltas):
                row(((7+3*c+i,1),(0,-g*delta),(1+i,delta)))
        terms = [(6,1),(0,-rec['base_value_interval'][0]-rec['half_second_remainder_interval'][0])]
        terms += [(1+i,x) for i,x in enumerate(p['wedge_anchor'])]
        terms += [(4+i,x) for i,x in enumerate(rec['affine_corner'][2:])]
        terms += [(7+3*c+i,-1) for i in range(3)]
        row(terms)
    B = p['context']['anchor_residual']+p['context']['outer_variation']
    objective = (B,)+p['context']['anchor_inner']+(F(1),)+(F(0),)*48
    return dict(rows=tuple(rows),rhs=tuple(rhs),objective=objective,objective_constant=-B,
        bounds=((F(0),F(1)),)+((None,None),)*(n-1),problem_sha256=_digest(p))


def propose_common_slopes(problem,*,max_denominator=1000000,time_limit=10):
    """Optional numerical proposal, followed by exact rational reconstruction.

    Only the recovered slopes are used. Any five finite slopes yield a
    checked conditional bound; numerical optimality is never a certificate.
    """
    if type(max_denominator) is not int or max_denominator<1:
        raise ValueError('Positive integer rational denominator cap required')
    if type(time_limit) not in (int,float) or not math.isfinite(time_limit) or time_limit<=0:
        raise ValueError('Positive finite time limit required')
    from scipy.optimize import linprog
    lp = perspective_lp(problem)
    slopes = (F(0),)*5
    status, failure = None, None
    try:
        result = linprog([-float(value) for value in lp['objective']],
            A_ub=[[float(value) for value in row] for row in lp['rows']],
            b_ub=[float(value) for value in lp['rhs']],bounds=lp['bounds'],method='highs',
            options={'time_limit':time_limit})
        status = int(result.status)
        if result.x is not None and result.x[0]>0 and all(math.isfinite(x) for x in result.x[:6]):
            slopes = tuple(F(float(value/result.x[0])).limit_denominator(max_denominator)
                           for value in result.x[1:6])
    except (ValueError,ArithmeticError,RuntimeError) as error:
        failure = str(error)
    proof = certify_common_slopes(problem,slopes)
    return dict(certificate=proof,numerical_status=status,numerical_failure=failure,
        exact_optimality_proved=False,optical_source_binding_verified=False)
