"""Analytic sparse first derivatives for the inverse-ray formulation.

Derivatives use twelve shared coordinates and six local angles at a time.
The neighboring rotor equations couple two such blocks. No perturbed optical
evaluations or dense whole-record derivative arrays are needed. At the kinks
of abs and max, the implementation selects the zero subderivative.
"""
import numpy as np
from scipy.sparse import coo_matrix, vstack

from .model import SRC, THK, HI


def _local_matrix(blocks, samples, n_samples):
    """Assemble contiguous row blocks from [globals12, local6] derivatives."""
    blocks = np.asarray(blocks)
    count, rows_per_sample, _ = blocks.shape
    columns = np.empty((count, 18), dtype=int)
    columns[:, :12] = np.arange(12)
    columns[:, 12:] = 12 + 6 * np.asarray(samples)[:, None] + np.arange(6)
    rows = np.broadcast_to(np.arange(count * rows_per_sample).reshape(
        count, rows_per_sample, 1), blocks.shape)
    cols = np.broadcast_to(columns[:, None, :], blocks.shape)
    matrix = coo_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())),
                        shape=(count * rows_per_sample, 12 + 6 * n_samples)).tocsr()
    matrix.eliminate_zeros()
    return matrix


def linearize_ray_states(vector, observed, times):
    """Return native data residuals, constraints and their exact sparse Jacobians.

    Equality rows and g<=0 inequality rows have the same order as the solver.
    Strict transmitted-branch acceptance remains a separate solver condition.
    """
    # Lazy import avoids a module initialization cycle with the solver.
    from .ray_state_inverse import _state, _constraints
    count = len(observed)
    state = _state(vector, count)
    equality, inequality, _ = _constraints(vector, state, times)
    a, b = state['incoming'], state['outgoing']
    v, B = state['vertical'], state['glass_vertical']
    C, Z = state['cosine_numerator'], state['contrast']
    n = vector[:3][None, :, None]
    delta = b - a
    length = np.hypot(delta, C)
    shape = (count, 3, 2, 18)
    da, db, dv, dn = (np.zeros(shape) for _ in range(4))
    for prism in range(3):
        dn[:, prism, :, prism] = 1.0
        for axis in range(2):
            db[:, prism, axis, 12 + 2 * prism + axis] = v[:, prism, axis]
            dv[:, prism, axis, 12 + 2 * prism + axis] = -b[:, prism, axis]
            if prism == 0:
                da[:, prism, axis, 3 + axis] = (
                    np.cos(np.deg2rad(vector[3 + axis])) * np.pi / 180)
            else:
                da[:, prism, axis, 12 + 2 * (prism - 1) + axis] = v[:, prism - 1, axis]
    dB = (n[..., None] * dn - a[..., None] * da) / B[..., None]
    dC = dB - dv
    ddelta = db - da
    ds = C[..., None] * (C[..., None] * ddelta - delta[..., None] * dC) / length[..., None]**3
    dZ = b[..., None] * da + a[..., None] * db + v[..., None] * dB + B[..., None] * dv
    denom = n * n - Z
    ratio = (Z - 1) / denom
    dratio = ((n * n - 1)[..., None] * dZ
              - (2 * n * (Z - 1))[..., None] * dn) / denom[..., None]**2
    gain = B * ratio / v
    thickness_gain = a * ratio / v
    slope = b / v
    dgain = (B / v)[..., None] * dratio + ratio[..., None] * (
        dB / v[..., None] - (B / v**2)[..., None] * dv)
    dthickness = (a / v)[..., None] * dratio + ratio[..., None] * (
        da / v[..., None] - (a / v**2)[..., None] * dv)
    dslope = db / v[..., None] - (b / v**2)[..., None] * dv

    # Differentiate the original ordered position recurrence. The data values
    # themselves come from the shared affine implementation in _state.
    beam = np.deg2rad(vector[3:5])
    position = np.broadcast_to(vector[10:12] + SRC * np.tan(beam), (count, 2)).copy()
    dposition = np.zeros((count, 2, 18))
    for axis in range(2):
        dposition[:, axis, 10 + axis] = 1.0
        dposition[:, axis, 3 + axis] = SRC * np.pi / (180 * np.cos(beam[axis])**2)
    for prism in range(3):
        gi = 8 if prism == 2 else 9
        distance = vector[gi]
        derivative = (gain[:, prism, :, None] * dposition
                      + position[:, :, None] * dgain[:, prism]
                      + THK * dthickness[:, prism] + distance * dslope[:, prism])
        derivative[:, :, gi] += slope[:, prism]
        position = gain[:, prism] * position + THK * thickness_gain[:, prism] + distance * slope[:, prism]
        dposition = derivative
    data_jac = _local_matrix(dposition, np.arange(count), count)

    normals = state['normals']
    dt = np.diff(times)
    rotation = 2 * np.pi * dt[:, None] * vector[None, 5:8]
    co, si = np.cos(rotation), np.sin(rotation)
    previous = np.empty((count - 1, 3, 2, 18))
    previous[:, :, 0] = -co[:, :, None] * ds[:-1, :, 0] + si[:, :, None] * ds[:-1, :, 1]
    previous[:, :, 1] = -si[:, :, None] * ds[:-1, :, 0] - co[:, :, None] * ds[:-1, :, 1]
    for prism in range(3):
        previous[:, prism, 0, 5 + prism] += 2 * np.pi * dt * (
            si[:, prism] * normals[:-1, prism, 0] + co[:, prism] * normals[:-1, prism, 1])
        previous[:, prism, 1, 5 + prism] += 2 * np.pi * dt * (
            -co[:, prism] * normals[:-1, prism, 0] + si[:, prism] * normals[:-1, prism, 1])
    equality_jac = (_local_matrix(previous.reshape(count - 1, 6, 18), np.arange(count - 1), count)
                    + _local_matrix(ds[1:].reshape(count - 1, 6, 18), np.arange(1, count), count))

    amplitude_jac = 2 * np.sum(normals[..., None] * ds, axis=2)
    initial = normals[0, :, 0] + 1j * normals[0, :, 1]
    origin_factor = np.exp(-2j * np.pi * vector[5:8] * times[0])
    reference = origin_factor * initial
    dreference = origin_factor[:, None] * (ds[0, :, 0] + 1j * ds[0, :, 1])
    for prism in range(3):
        dreference[prism, 5 + prism] += -2j * np.pi * times[0] * reference[prism]
    phase_slope = np.tan(np.deg2rad(HI[6:9]))
    sector_jac = (np.sign(reference.imag)[:, None] * dreference.imag
                  - (phase_slope * np.sign(reference.real))[:, None] * dreference.real)
    # Smooth equivalent of the two signed native phase sectors. This is useful
    # to smooth constrained optimizers; its gradient vanishes at zero wedge.
    smooth_sector = reference.imag**2 - phase_slope**2 * reference.real**2
    dsmooth_sector = (2 * reference.imag[:, None] * dreference.imag
                      - (2 * phase_slope**2 * reference.real)[:, None] * dreference.real)
    smooth_sector_jac = _local_matrix(dsmooth_sector[None], np.array([0]), count)
    inequality_jac = vstack((
        _local_matrix(-dZ.reshape(count, 6, 18), np.arange(count), count),
        _local_matrix(-dC.reshape(count, 6, 18), np.arange(count), count),
        _local_matrix(amplitude_jac, np.arange(count), count),
        _local_matrix(sector_jac[None], np.array([0]), count)), format='csr')
    return dict(data=(state['prediction'] - observed).ravel(), data_jac=data_jac,
                equality=equality, equality_jac=equality_jac,
                inequality=inequality, inequality_jac=inequality_jac, state=state,
                smooth_sector=smooth_sector, smooth_sector_jac=smooth_sector_jac)


def residual_and_jacobian(vector, scan, clock, data_scale, penalty,
                          equality_dual, inequality_dual):
    """Assemble the scaled PHR augmented residual and its sparse Jacobian."""
    values = linearize_ray_states(vector, scan, clock)
    root_penalty = np.sqrt(penalty)
    shifted = values['inequality'] + inequality_dual / penalty
    residual = np.r_[values['data'] / data_scale,
                     root_penalty * (values['equality'] + equality_dual / penalty),
                     root_penalty * np.maximum(shifted, 0.0)]
    jacobian = vstack((values['data_jac'] / data_scale,
                      root_penalty * values['equality_jac'],
                      values['inequality_jac'].multiply((root_penalty * (shifted > 0))[:, None])),
                     format='csr')
    return residual, jacobian
