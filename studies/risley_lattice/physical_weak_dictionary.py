"""Physical first-order sideband initializer for one weak prism.

This observation-only candidate generator uses a zero-wedge chart. Downstream
optics modulate the missing prism's sinusoid, so its whole sideband pattern is
matched instead of interpreting one residual FFT line as its fundamental.
No nonlinear recovery is performed here. Every returned full-18 candidate must
be released and checked with the unchanged nonlinear/canonical model.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from .model import DT, LO, HI, RG
from .separable import ProjectedResidual, NONLINEAR, LINEAR, affine_geometry
from .precision import smooth_jacobian
from .fmodel import forward_point


def _phasor_fit(gram, rhs, radius, phase_cap):
    """Minimize the two-coefficient quadratic over the two native phase sectors.

    Each signed sector is the intersection of a disk and a convex cone. Its
    minimizer is either the disk minimizer or lies on a bounding ray. This
    small numerical solve proposes coefficients; it is not a certificate.
    """
    eig, vectors = np.linalg.eigh((gram + gram.T)/2)
    eig = np.maximum(eig, 0.)
    transformed = vectors.T @ rhs
    tolerance = max(float(eig[-1]), np.finfo(float).tiny) * 64*np.finfo(float).eps
    positive = eig > tolerance
    beta_eig = np.divide(transformed, eig, out=np.zeros(2), where=positive)
    if np.linalg.norm(beta_eig) > radius:
        left, right = 0., max(np.linalg.norm(transformed)/radius, tolerance)
        for _ in range(55):
            middle = (left+right)/2
            if np.linalg.norm(transformed/(eig+middle)) > radius:
                left = middle
            else:
                right = middle
        beta_eig = transformed/(eig+right)
    beta = vectors @ beta_eig
    tangent = np.tan(phase_cap)
    options = [np.zeros(2)]
    if abs(beta[1]) <= tangent*abs(beta[0]) + 1e-13*radius:
        options.append(beta)
    for sign in (-1., 1.):
        for phase in (-phase_cap, phase_cap):
            direction = sign*np.array([np.cos(phase), np.sin(phase)])
            curvature = float(direction @ gram @ direction)
            amplitude = (float(direction @ rhs)/curvature if curvature > tolerance else 0.)
            options.append(np.clip(amplitude, 0., radius)*direction)
    costs = [float(item @ gram @ item - 2*rhs @ item) for item in options]
    chosen = int(np.argmin(costs))
    return options[chosen], costs[chosen]


def _templates(background, weak, n_points, time_limit):
    """Derivative wrt Cartesian rotor components at zero wedge.

    The complex-step parameter is tan(ax), to first order at ax=0. The two
    auxiliary phase settings (0 and90 degrees) are derivative directions,
    not physical phase proposals. At zero wedge, the secondary-normal square
    has zero first derivative, so each response affects only its own axis.
    """
    step = 1e-25
    batch = np.broadcast_to(background, (2,18)).astype(complex).copy()
    batch[:,weak] = 0.
    batch[:,3+weak] = 1j*step*180/np.pi
    batch[:,6+weak] = (0.,90.)
    offset, design = affine_geometry(batch, n_points, time_limit)
    positions = offset + np.einsum('kmi,ki->km', design, batch[:,LINEAR])
    return positions[0,0::2].imag/step, positions[1,1::2].imag/step


def physical_weak_dictionary(x0, pattern, *, weak_threshold_deg=2.0,
                             max_grid=1121, max_refine=5):
    """Return (full18_candidates, metadata), without running nonlinear recovery.

    The weak prism is selected from the saved estimate only. A bounded linear
    fit updates its zero-wedge background's four affine nuisance coordinates.
    Other nonlinear background parameters, including glass, remain proposal
    values. Their first-order effects are projected out when scoring templates.
    Search covers signed speeds [-3.5,3.5] on at most1121 grid points, followed
    by at most5 bounded scalar frequency refinements (24 iterations each).
    Candidate ordering uses observations only; there is no truth argument.
    """
    x0 = np.asarray(x0, dtype=float)
    y = np.asarray(pattern, dtype=float)
    if x0.shape != (18,) or not np.isfinite(x0).all() or np.any(x0<LO) or np.any(x0>HI):
        raise ValueError('Expected a finite saved estimate in the native prior')
    if y.ndim != 2 or y.shape[1] != 2 or len(y)<200 or not np.isfinite(y).all():
        raise ValueError('Expected at least200 finite ordered two-axis samples')
    if not np.isfinite(weak_threshold_deg) or not 0 < weak_threshold_deg <= 18:
        raise ValueError('Invalid weak-prism threshold')
    if not isinstance(max_grid,(int,np.integer)) or isinstance(max_grid,bool) or not 3 <= max_grid <= 1121:
        raise ValueError('Grid cap must be an integer from3 through1121')
    if not isinstance(max_refine,(int,np.integer)) or isinstance(max_refine,bool) or not 1 <= max_refine <= 5:
        raise ValueError('Refinement cap must be an integer from1 through5')
    eligible = np.flatnonzero(np.abs(x0[3:6]) < weak_threshold_deg)
    if not len(eligible):
        return [], {'status':'no_weak_saved_prism', 'accuracy_certified':False}
    weak = int(eligible[np.argmin(np.abs(x0[3+eligible]))])
    n_points, time_limit = len(y), len(y)*DT
    background = x0.copy()
    background[3+weak] = 0.
    projection = ProjectedResidual(background, y.ravel(), np.ones(2*n_points,dtype=bool),
                                   n_points, time_limit)
    residual = -projection.fun(background[NONLINEAR])
    background = projection.v.copy()
    # A smooth complex-step chart requires the strict physical branch. This is
    # a refusal check, not a classification if an interval cannot establish it.
    _, _, margins = forward_point(background,n_points,time_limit)
    response_x,response_y = _templates(background,weak,n_points,time_limit)
    # Retain all other physical columns. The weak glass remains a proposal
    # value and is excluded from this nuisance tangent to expose its signal.
    excluded = {weak,3+weak,6+weak,9+weak}
    nuisance = np.array([i for i in range(18) if i not in excluded])
    J = smooth_jacobian(background,n_points,time_limit)[:,nuisance]*RG[nuisance]
    U,singular,_ = np.linalg.svd(J,full_matrices=False)
    tolerance = max(J.shape)*np.finfo(float).eps*(singular[0] if len(singular) else 0.)
    rank = int(np.count_nonzero(singular > tolerance))
    nuisance_basis = U[:,:rank]
    residual = residual - nuisance_basis @ (nuisance_basis.T @ residual)
    residual_norm2 = float(residual @ residual)
    times = np.arange(0,time_limit,time_limit/n_points)[:n_points]
    radius = float(np.tan(np.deg2rad(HI[3+weak])))
    phase_cap = float(np.deg2rad(HI[6+weak]))
    scores_evaluated = 0

    def score(speed):
        nonlocal scores_evaluated
        scores_evaluated += 1
        angle = 2*np.pi*float(speed)*times
        cosine,sine = np.cos(angle),np.sin(angle)
        dictionary = np.empty((2*n_points,2))
        dictionary[0::2,0] = response_x*cosine
        dictionary[1::2,0] = response_y*sine
        dictionary[0::2,1] = -response_x*sine
        dictionary[1::2,1] = response_y*cosine
        dictionary -= nuisance_basis @ (nuisance_basis.T @ dictionary)
        gram, rhs = dictionary.T @ dictionary, dictionary.T @ residual
        beta, correction = _phasor_fit(gram,rhs,radius,phase_cap)
        return max(0.,residual_norm2+correction), beta

    grid = np.linspace(float(LO[weak]),float(HI[weak]),int(max_grid))
    grid_scores = np.array([score(frequency)[0] for frequency in grid])
    minima = [i for i in range(len(grid))
              if (i==0 or grid_scores[i]<=grid_scores[i-1]) and
                 (i==len(grid)-1 or grid_scores[i]<=grid_scores[i+1])]
    minima.sort(key=lambda i:(grid_scores[i],i))
    selected = []
    separation = max(1/time_limit, float(grid[1]-grid[0]))
    for index in minima:
        if all(abs(grid[index]-grid[other]) >= separation for other in selected):
            selected.append(index)
        if len(selected) == max_refine:
            break
    records = []
    for index in selected:
        left,right = grid[max(index-1,0)],grid[min(index+1,len(grid)-1)]
        best_frequency = float(grid[index])
        best_score,best_beta = score(best_frequency)
        refinement = minimize_scalar(lambda f:score(f)[0],bounds=(float(left),float(right)),
                                     method='bounded',options={'maxiter':24,'xatol':1e-9})
        if refinement.fun < best_score:
            best_frequency = float(refinement.x)
            best_score,best_beta = score(best_frequency)
        magnitude = float(np.linalg.norm(best_beta))
        if magnitude == 0:
            continue
        sign = 1. if best_beta[0]>=0 else -1.
        phase = float(np.rad2deg(np.arctan2(sign*best_beta[1],sign*best_beta[0])))
        candidate = background.copy()
        candidate[weak] = best_frequency
        candidate[3+weak] = sign*np.rad2deg(np.arctan(magnitude))
        candidate[6+weak] = np.clip(phase,LO[6+weak],HI[6+weak])
        candidate = np.clip(candidate,LO,HI)
        records.append({'candidate':candidate, 'frequency':best_frequency,
                        'phasor':best_beta.tolist(), 'projected_linear_score':float(best_score),
                        'relative_linear_improvement':float((residual_norm2-best_score)/max(residual_norm2,np.finfo(float).tiny)),
                        'refinement_nfev':int(refinement.nfev),
                        'refinement_success':bool(refinement.success)})
    records.sort(key=lambda item:(item['projected_linear_score'],item['frequency']))
    metadata = {'status':'proposals' if records else 'no_nonzero_proposal', 'weak_prism':weak,
                'saved_weak_angle_deg':float(x0[3+weak]), 'saved_weak_speed':float(x0[weak]),
                'glass_proposal':float(x0[9+weak]), 'background':background.tolist(),
                'background_physical_margins':margins, 'nuisance_parameters':nuisance.tolist(),
                'nuisance_rank':rank, 'nuisance_singular_values':singular.tolist(),
                'grid_points':len(grid), 'refined_basins':len(selected),
                'frequency_scores_evaluated':scores_evaluated,
                'projected_background_norm2':residual_norm2,
                'response_norms':[float(np.linalg.norm(response_x)),float(np.linalg.norm(response_y))],
                'proposals':[{key:value for key,value in item.items() if key!='candidate'} for item in records],
                'all18_must_be_released':True, 'accuracy_certified':False,
                'scope':'First-order observation-only initializer; local background and frequency-grid completeness are not proved.'}
    return [item['candidate'] for item in records],metadata
