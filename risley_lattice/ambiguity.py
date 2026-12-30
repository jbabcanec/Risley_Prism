"""Interval-checked two-system witnesses on an explicit uniform sample grid.

Candidate generation is arbitrary. Only the final endpoint evaluations give
a deterministic statement, under fmodel/ivx's arithmetic and physics scope.
"""
import numpy as np

from .model import LO, HI, N_PAR, RG
from .fmodel import forward_point
from .ivx import MarginError, msub, ihi, ilo


def certify_pair(a, b, *, n_points=200, time_limit=10., smask=None,
                 pattern=None, eta=None, tolerance=None):
    """Check two admissible systems and bound their unavoidable ambiguity.

    If ||F(a)-F(b)||_inf <= 2 eta, their midpoint observation is compatible
    with both systems. Every estimator has worst-case error at least
    |a_j-b_j|/2 in coordinate j for that common observation. If pattern is
    supplied, also report the hard error bound making BOTH endpoints
    compatible with that specific observation. These are different scopes.

    tolerance is an optional 18-vector in physical/native parameter units.
    A coordinate floor STRICTLY above it rules out a uniform guarantee.
    With no eta supplied, return certified sufficient noise thresholds for
    this witness, not an optimal/necessary sensor specification.
    """
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    if any(x.shape!=(N_PAR,) or not np.isfinite(x).all() or
           np.any(x<LO) or np.any(x>HI) for x in (a,b)):
        raise ValueError('Endpoints must be finite 18-vectors inside LO..HI')
    if not isinstance(n_points,(int,np.integer)) or n_points<1 or not np.isfinite(time_limit) or time_limit<=0:
        raise ValueError('Invalid sampling grid')
    mask=np.ones(n_points,dtype=bool) if smask is None else np.asarray(smask,dtype=bool)
    if mask.shape!=(n_points,) or not mask.any():
        raise ValueError('Expected a nonempty sample mask matching the grid')
    y=None if pattern is None else np.asarray(pattern,dtype=float)
    if y is not None and (y.shape!=(n_points,2) or not np.isfinite(y).all()):
        raise ValueError('Observation does not match grid')
    if eta is not None and (np.ndim(eta)!=0 or not np.isfinite(eta) or eta<0):
        raise ValueError('eta must be a finite nonnegative hard error bound')
    tol=None if tolerance is None else np.asarray(tolerance,dtype=float)
    if tol is not None and (tol.shape!=(N_PAR,) or not np.isfinite(tol).all() or np.any(tol<0)):
        raise ValueError('Tolerance must be a nonnegative finite 18-vector')
    keep=np.repeat(mask,2)
    try:
        fa,ra,ma=forward_point(a,n_points,time_limit,smask=mask)
        fb,rb,mb=forward_point(b,n_points,time_limit,smask=mask)
    except MarginError as error:
        return dict(ok=False,reason=str(error),scope='physical branch not certified')
    dm,dr=msub(fa[keep],ra[keep],fb[keep],rb[keep])
    separation=float(np.max(ihi(abs(dm),dr)))
    common_eta=float(np.nextafter(.5*separation,np.inf))
    pm,pr=msub(a,0.,b,0.)
    floors=np.maximum(0.,np.nextafter(.5*np.maximum(0.,ilo(abs(pm),pr)),-np.inf))
    observation_bounds=None
    if y is not None:
        observation_bounds=[]
        for f,r in ((fa,ra),(fb,rb)):
            dm,dr=msub(f[keep],r[keep],y.ravel()[keep],0.)
            observation_bounds.append(float(np.max(ihi(abs(dm),dr))))
    at_common=None if eta is None else bool(eta>=common_eta)
    at_actual=None if eta is None or y is None else bool(max(observation_bounds)<=eta)
    exceeds=None if tol is None else (floors>tol)
    return dict(ok=True,n_points=n_points,time_limit=float(time_limit),retained_samples=int(mask.sum()),
        separation_upper=separation,common_observation_eta=common_eta,
        actual_observation_eta=None if y is None else max(observation_bounds),
        observation_bounds=observation_bounds,coordinate_floors=floors,
        scaled_floors=np.maximum(0.,np.nextafter(floors/RG,-np.inf)),
        eta=eta,ambiguous_common_observation=at_common,ambiguous_actual_observation=at_actual,
        exceeds_tolerance=exceeds,
        uniform_accuracy_impossible=None if tol is None or eta is None else bool(at_common and np.any(exceeds)),
        actual_accuracy_impossible=None if tol is None or eta is None or y is None else bool(at_actual and np.any(exceeds)),
        margins={key:min(ma[key],mb[key]) for key in ma},
        arithmetic_assumptions='ivx A-fp and A-libm',
        scope='two endpoints on the declared grid; no global uniqueness or optimal floor claim')
