"""Exact collective small-wedge exclusion from observed temporal excursion.

No optical evaluation or optimizer. The rational envelope is proved in
paper/SCAN_EXCURSION_BOUND.md for the repository's reduced three-prism model
and full nuisance-parameter prior. The result bounds max_i |tan(ax_i)|; it
does not identify any prism or recover an individual parameter.
"""
from fractions import Fraction as F

RADIUS_CAP = F(1, 60)
INDEX_UPPER = F(181, 100)
DEFLECTION_GAIN = F(101, 100)
GLASS_SLOPE_CAP = F(12, 23)
AIR_SLOPE_CAP = F(3, 4)
GLASS_SLOPE_LIPSCHITZ = F(9, 8)
AIR_SLOPE_LIPSCHITZ = F(125, 64)


def excursion_envelope(radius):
    """Exact bound |F_axis(t)-constant_flat_reference| <= returned error.

    radius bounds all three absolute wedge tangents. The reference retains
    the same unknown glass indices, geometry, beam and source coordinates.
    """
    radius = F(radius)
    if not 0 <= radius <= RADIUS_CAP:
        raise ValueError('The proved small-wedge radius lies in [0,1/60]')
    error = F(0)
    stages = []
    for i, reference_exit_cap, next_gap in zip((1, 2, 3), (F(37, 4), F(18), F(107, 4)), (15, 15, 200)):
        glass_slope_error = GLASS_SLOPE_LIPSCHITZ*(i-1)*DEFLECTION_GAIN*radius
        air_slope_error = AIR_SLOPE_LIPSCHITZ*i*DEFLECTION_GAIN*radius
        exit_error = (error+3*glass_slope_error+radius*GLASS_SLOPE_CAP*reference_exit_cap)/(1-radius*GLASS_SLOPE_CAP)
        next_error = (1+radius*AIR_SLOPE_CAP)*exit_error+next_gap*air_slope_error+radius*AIR_SLOPE_CAP*reference_exit_cap
        stages.append(dict(prism=i, flat_entry_error=error, glass_slope_error=glass_slope_error,
                           air_slope_error=air_slope_error, tilted_exit_error=exit_error,
                           next_flat_error=next_error, flat_reference_exit_abs_upper=reference_exit_cap,
                           next_gap_upper=F(next_gap)))
        error = next_error
    return dict(radius=radius, constant_reference_error=error,
                pairwise_excursion_upper=2*error, stages=stages)


def exclude_small_wedges(observations, eta, radius):
    """Verify the exact excursion inequality for a stated rational radius.

    Floats, if supplied, denote their exact stored binary64 rational values.
    eta is a deterministic per-coordinate error bound, including any required
    model/data discrepancy. Its validity is a caller obligation.
    """
    rows = [[F(value) for value in row] for row in observations]
    eta = F(eta)
    if eta < 0 or len(rows) < 2 or any(len(row) != 2 for row in rows):
        raise ValueError('At least two 2D observations and nonnegative eta required')
    ranges = [max(row[j] for row in rows)-min(row[j] for row in rows) for j in (0, 1)]
    axis = max(range(2), key=lambda j: ranges[j])
    envelope = excursion_envelope(radius)
    gap = ranges[axis]-2*eta-envelope['pairwise_excursion_upper']
    return dict(excluded=gap > 0, exact_arithmetic=True, collective=True,
                radius=F(radius), eta=eta, axis=axis, coordinate_ranges=ranges,
                observed_excursion=ranges[axis], required_physical_excursion=ranges[axis]-2*eta,
                strict_exclusion_gap=gap, envelope=envelope,
                conclusion='Every compatible system has max_i |tan(ax_i)| > radius' if gap > 0 else 'No exclusion at this radius',
                nuisance_parameters_fixed=0, individual_coordinate_recovery=False,
                scope='Reduced exact three-prism model and full declared nuisance prior; deterministic eta required')


def certified_radius_on_grid(observations, eta, denominator=1000000):
    """Find the largest excluded rational grid point up to the proved cap.

    This is a scalar exact-arithmetic search through an analytic inequality;
    it does not solve an inverse problem or evaluate the optical forward map.
    """
    if not isinstance(denominator, int) or isinstance(denominator, bool) or denominator < 60:
        raise ValueError('Integer grid denominator >=60 required')
    flat = exclude_small_wedges(observations, eta, F(0))
    if not flat['excluded']:
        return flat
    lower, upper = 0, denominator//60
    while lower < upper:
        middle = (lower+upper+1)//2
        if exclude_small_wedges(observations, eta, F(middle, denominator))['excluded']:
            lower = middle
        else:
            upper = middle-1
    result = exclude_small_wedges(observations, eta, F(lower, denominator))
    result['grid_denominator'] = denominator
    result['largest_excluded_point_on_declared_grid'] = True
    return result
