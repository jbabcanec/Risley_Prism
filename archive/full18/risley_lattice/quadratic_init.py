"""Physical quadratic-jet proposals on the native observation grid.

The coefficient inverse is exact at normal beam incidence with nonzero
source offset and wedges. Fitting a finite polynomial to moving data does
NOT recover the exact jet. Thus this module proposes starting points only;
all 18 coordinates must subsequently be released and the exact physical
forward model must check the result. No recovery or error certificate is
asserted here. See paper/QUADRATIC_PHYSICAL_INITIALIZER_2026_09_22.md.
"""
from itertools import permutations, product
import numpy as np

from .model import DT, LO, HI


class QuadraticSeedError(ValueError):
    """The supplied coefficients do not support this physical seed chart."""


def monomials(degree=3):
    return tuple(sorted((p for p in product(range(degree+1), repeat=3)
                         if sum(p) <= degree), key=lambda p: (sum(p), p)))


POWERS = monomials(3)
INDEX = {power: i for i, power in enumerate(POWERS)}


def normal_quadratic_readout(p, linear, diagonal, mixed):
    """Invert one axis's exact normal-incidence second jet.

mixed is [q12,q13,q23], in physical chain order; coefficients multiply
u_i*u_j directly (they are not doubled Hessian entries). Returns signed
wedge sines, indices, geometry and the redundant first-lever discrepancy.
No clipping or assumptions about the unknown hardware are hidden here.
"""
    p = float(p)
    linear = np.asarray(linear, float)
    diagonal = np.asarray(diagonal, float)
    mixed = np.asarray(mixed, float)
    if any(v.shape != (3,) for v in (linear, diagonal, mixed)):
        raise QuadraticSeedError('Expected three linear, diagonal and mixed coefficients')
    if not np.isfinite(np.r_[p, linear, diagonal, mixed]).all():
        raise QuadraticSeedError('Nonfinite coefficients')
    if p == 0 or np.any(linear == 0) or np.any(diagonal == 0) or np.any(mixed == 0):
        raise QuadraticSeedError('This chart needs nonzero source offset and wedges')
    b = -diagonal/p
    if np.any(b <= 0):
        raise QuadraticSeedError('Diagonal signs contradict the normal physical jet')
    q12, q13, q23 = mixed
    rho = q12*q23/(q13*diagonal[1])
    if not 0 < rho < 1:
        raise QuadraticSeedError('Middle-index ratio outside the physical branch')
    n2 = 1/(1-rho)
    n1 = 1+q12*q12*n2*n2/(diagonal[0]*diagonal[1]*(n2-1))
    R = diagonal[1]*diagonal[2]*(n2-1)/(q23*q23)
    if R <= 4:
        raise QuadraticSeedError('Last-index reciprocal branches do not separate')
    n3 = 2/(1+np.sqrt(1-4/R))  # n<2 branch; avoids subtraction cancellation
    glass = np.array([n1,n2,n3])
    if not np.isfinite(glass).all() or np.any(glass < LO[9:12]) or np.any(glass > HI[9:12]):
        raise QuadraticSeedError('Recovered glass outside the native prior')
    wedge = np.sign(linear)*np.sqrt(b/(glass-1))
    if np.any(np.abs(wedge) >= 1):
        raise QuadraticSeedError('Invalid wedge sine')
    pairs = ((0,1),(0,2),(1,2))
    expected_mixed = np.array([-p*wedge[i]*wedge[j]*(glass[i]-1)*(glass[j]-1)/glass[j]
                               for i,j in pairs])
    if np.any(np.sign(expected_mixed) != np.sign(mixed)):
        raise QuadraticSeedError('Mixed signs contradict the signed wedge branch')
    lever = linear/(wedge*(glass-1))
    d = lever[2]
    gap = lever[1]-d-3/glass[2]
    expected_first = d+2*gap+3/glass[1]+3/glass[2]
    if not np.isfinite(lever).all() or not np.isfinite(gap) or d <= 0 or gap <= 0:
        raise QuadraticSeedError('Nonpositive reconstructed propagation distance')
    return dict(wedge_sines=wedge, glass=glass, d=float(d), gap=float(gap),
                source=p, first_lever_discrepancy=float(lever[0]-expected_first),
                mixed_roundtrip_error=float(np.max(np.abs(expected_mixed-mixed))))


def _coefficient(coefficients, rotor_powers):
    return float(coefficients[INDEX[tuple(rotor_powers)]])


def _read_order(coefficients, order):
    linear, diagonal, mixed = [], [], []
    for i in order:
        power = [0,0,0]
        power[i] = 1
        linear.append(_coefficient(coefficients,power))
        power[i] = 2
        diagonal.append(_coefficient(coefficients,power))
    for i,j in ((0,1),(0,2),(1,2)):
        power = [0,0,0]
        power[order[i]] = power[order[j]] = 1
        mixed.append(_coefficient(coefficients,power))
    return normal_quadratic_readout(coefficients[INDEX[(0,0,0)]],linear,diagonal,mixed)


def fit_native_jets(pattern, speeds, phases_deg, *, dt=DT):
    """Degree-three finite-grid projection; never labeled an exact Taylor jet.

Speeds/phases are trial rotor values, not calibration. Returned diagnostics
describe the numerical design only and carry no deterministic error claim.
"""
    y = np.asarray(pattern,float)
    speeds, phases_deg = np.asarray(speeds,float), np.asarray(phases_deg,float)
    if y.ndim != 2 or y.shape[1] != 2 or len(y) < len(POWERS) or not np.isfinite(y).all():
        raise QuadraticSeedError('Expected finite ordered two-axis observations')
    if speeds.shape != (3,) or phases_deg.shape != (3,) or not np.isfinite(np.r_[speeds,phases_deg]).all():
        raise QuadraticSeedError('Expected three finite trial speeds and phases')
    if np.ndim(dt) != 0 or not np.isfinite(dt) or dt <= 0:
        raise QuadraticSeedError('Expected positive sample spacing')
    angles = 2*np.pi*np.arange(len(y))[:,None]*dt*speeds+np.deg2rad(phases_deg)
    coefficients, diagnostics = [], []
    for axis, states in enumerate((np.cos(angles),np.sin(angles))):
        design = np.column_stack([np.prod(states**power,axis=1) for power in POWERS])
        coeff, _, rank, singular = np.linalg.lstsq(design,y[:,axis],rcond=None)
        if rank < len(POWERS):
            raise QuadraticSeedError('Rotor design is numerically rank deficient')
        coefficients.append(coeff)
        diagnostics.append(dict(rank=int(rank), condition=float(singular[0]/singular[-1]),
                                projection_residual_inf=float(np.max(np.abs(design@coeff-y[:,axis])))))
    return np.array(coefficients), diagnostics


def propose_quadratic_seeds(pattern, speeds, phases_deg, *, dt=DT):
    """At most twelve full18 seeds: both axes and all six physical orders.

All coordinates are proposals. Beam angles start at zero and MUST be free
in subsequent full18 completion. Each proposal obeys the native parameter
box, but optical validity and agreement with exact observations are unchecked.
The caller supplies observation-derived trial rotors; no truth is accepted.
    """
    speeds, phases_deg = np.asarray(speeds,float), np.asarray(phases_deg,float)
    if speeds.shape != (3,) or phases_deg.shape != (3,) or not np.isfinite(np.r_[speeds,phases_deg]).all():
        raise QuadraticSeedError('Expected three finite trial speeds and phases')
    if np.any(speeds < LO[:3]) or np.any(speeds > HI[:3]):
        raise QuadraticSeedError('Trial speeds outside the native prior')
    # Map fundamental phase to the native signed-wedge convention.
    wrapped = (phases_deg+180)%360-180
    phases = np.where(np.abs(wrapped)>90,(wrapped%360)-180,wrapped)
    if phases.shape != (3,) or np.any(phases < LO[6:9]) or np.any(phases > HI[6:9]):
        raise QuadraticSeedError('Trial phases lie outside native signed-wedge sectors')
    coefficients, diagnostics = fit_native_jets(pattern,speeds,phases,dt=dt)
    proposals, rejected = [], []
    for order in permutations(range(3)):
        order_array = np.array(order)
        for axis in range(2):
            try:
                shape = _read_order(coefficients[axis],order)
                v = np.zeros(18)
                v[:3], v[6:9] = speeds[order_array], phases[order_array]
                v[3:6] = np.rad2deg(np.arcsin(shape['wedge_sines']))
                v[9:12], v[12], v[13] = shape['glass'], shape['d'], shape['gap']
                v[16:18] = coefficients[:,INDEX[(0,0,0)]]
                if not np.isfinite(v).all() or np.any(v < LO) or np.any(v > HI):
                    raise QuadraticSeedError('Proposed full18 vector outside native prior')
                proposals.append(dict(parameters=v, order=list(order), axis='xy'[axis],
                                      first_lever_discrepancy=shape['first_lever_discrepancy'],
                                      mixed_roundtrip_error=shape['mixed_roundtrip_error']))
            except QuadraticSeedError as exc:
                rejected.append(dict(order=list(order),axis='xy'[axis],reason=str(exc)))
    proposals.sort(key=lambda item: abs(item['first_lever_discrepancy']))
    return proposals, dict(status='PROPOSALS_ONLY' if proposals else 'NO_QUADRATIC_SEED',
                           projection=diagnostics, rejected=rejected,
                           incidence_assumption='normal for coefficient inverse; zero proposal for completion',
                           physical_validity_checked=False, accuracy_certified=False)
