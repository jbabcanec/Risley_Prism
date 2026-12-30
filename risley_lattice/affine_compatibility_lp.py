"""Exact certificates for a box-constrained affine minimax correction.

The optimizer supplies proposals only. Exact rational primal residuals and
a normalized dual vector certify the objective gap independently of solver
status, feasibility tolerances, rank, or conditioning. No optical model is
evaluated here. The caller binds the affine surrogate to physical optics.
"""
from fractions import Fraction as F

from .poly_dual import exact_rational


def _inputs(matrix, target, bounds):
    A = tuple(tuple(map(exact_rational, row)) for row in matrix)
    b = tuple(map(exact_rational, target))
    box = tuple(tuple(map(exact_rational, bound)) for bound in bounds)
    if not A or len(A) != len(b) or not box:
        raise ValueError('Expected a nonempty affine residual and finite box')
    if any(len(row) != len(box) for row in A):
        raise ValueError('Matrix columns must match the box dimension')
    if any(len(bound) != 2 or bound[0] > bound[1] for bound in box):
        raise ValueError('Expected ordered finite box endpoints')
    return A, b, box


def certify_affine_minimax(matrix, target, bounds, proposed_step,
                           proposed_dual, *, objective_gap_allowance):
    """Certify min_{x in box} ||b-Ax||_infinity using arbitrary proposals.

    The step is clipped to the exact box; no unverified primal feasibility
    is used. Normalize lambda by max(1,||lambda||_1). For h=A^T lambda,
    every feasible x satisfies

      ||b-Ax||_infinity >= lambda^T b - sum_j max(l_j*h_j,u_j*h_j).

    The candidate's exact residual gives the upper bound. Thus their gap
    is certified even for a singular model or a nonoptimal solver result.
    """
    A, b, box = _inputs(matrix, target, bounds)
    proposal = tuple(map(exact_rational, proposed_step))
    dual = tuple(map(exact_rational, proposed_dual))
    allowance = exact_rational(objective_gap_allowance)
    if len(proposal) != len(box) or len(dual) != len(b) or allowance < 0:
        raise ValueError('Proposal dimensions or objective-gap allowance are invalid')
    x = tuple(min(hi, max(lo, v)) for v, (lo, hi) in zip(proposal, box))
    residual = tuple(rhs-sum((a*v for a, v in zip(row, x)), F(0))
                     for row, rhs in zip(A, b))
    upper = max(map(abs, residual))
    norm = max(F(1), sum(map(abs, dual), F(0)))
    lam = tuple(v/norm for v in dual)
    h = tuple(sum((lam[i]*A[i][j] for i in range(len(b))), F(0))
              for j in range(len(box)))
    lower = max(F(0), sum((v*rhs for v, rhs in zip(lam, b)), F(0))
                -sum((max(lo*v, hi*v) for (lo, hi), v in zip(box, h)), F(0)))
    assert lower <= upper
    gap = upper-lower
    return dict(step=x,box_feasible=True,affine_residual_upper=upper,
                affine_residuals=residual,objective_lower=lower,
                objective_gap_upper=gap,objective_gap_allowance=allowance,
                requested_gap_certified=gap <= allowance,normalized_dual=lam,
                original_proposal_clipped=proposal != x,
                numerical_optimizer_status_trusted=False,
                arithmetic='exact rational primal and support-function dual',
                physical_compatibility_proved=False,optical_record_evaluations=0)


def propose_affine_minimax(matrix, target, bounds, *, objective_gap_allowance=F(1,10**8)):
    """Scale a numerical LP proposal, then verify it using the exact inputs.

    Failure to meet the requested certified gap returns that fact; it is
    not physical impossibility. No numerical LP status proves a claim.
    """
    import numpy as np
    from scipy.optimize import linprog

    A, b, box = _inputs(matrix, target, bounds)
    mid = tuple((lo+hi)/2 for lo, hi in box)
    half = tuple((hi-lo)/2 for lo, hi in box)
    rhs = tuple(v-sum((a*c for a, c in zip(row, mid)), F(0))
                for row, v in zip(A, b))
    scaled = tuple(tuple(a*r for a, r in zip(row, half)) for row in A)
    scale = max(F(1,10**300), max(map(abs, rhs)),
                max(sum(map(abs,row), F(0)) for row in scaled))
    An = np.asarray([[float(a/scale) for a in row] for row in scaled])
    bn = np.asarray([float(v/scale) for v in rhs])
    m, n = An.shape
    constraints = np.vstack((np.column_stack((An,-np.ones(m))),
                             np.column_stack((-An,-np.ones(m)))))
    result = linprog(np.r_[np.zeros(n),1.], A_ub=constraints,
                     b_ub=np.r_[bn,-bn], bounds=[(-1.,1.)]*n+[(0.,None)],
                     method='highs', options=dict(primal_feasibility_tolerance=1e-9,
                                                 dual_feasibility_tolerance=1e-9))
    if result.x is None or not np.isfinite(result.x).all():
        step, dual = mid, [F(0)]*m
    else:
        step = tuple(c+r*F(float(v)) for c,r,v in zip(mid,half,result.x[:n]))
        marginals = getattr(getattr(result,'ineqlin',None),'marginals',None)
        if marginals is None or len(marginals) != 2*m or not np.isfinite(marginals).all():
            dual = [F(0)]*m
        else:
            dual = [F(float(marginals[i]))-F(float(marginals[m+i])) for i in range(m)]
    proof = certify_affine_minimax(A,b,box,step,dual,
                                  objective_gap_allowance=objective_gap_allowance)
    proof['optimizer_status'] = int(result.status)
    proof['optimizer_message'] = str(result.message)
    return proof
