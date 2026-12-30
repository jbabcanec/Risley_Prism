"""Sharp a priori worst-case native accuracy over the original full18 prior.

This is a worst-case theorem, NOT a verdict on an individual observed record.
The original prior admits two strictly physical zero-output systems whose
screen distances differ by 150. No estimator can guarantee error below 75
in the maximum native-coordinate norm for every allowed system. The prior
midpoint attains 75, so the minimax bound is sharp. It holds even with exact
continuous-time observations, hence with every finite sample count/noise cap.

This does not preclude observation-checkable success regimes for other data.
There is no optimizer, optical inverse, archive access, or timed proof call.
"""
from fractions import Fraction as F
import hashlib
from pathlib import Path

from .model import LO, HI, NAMES
from .noise_regime import _tolerance


INVISIBLE_FLAT_COORDINATES = (0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13)


def _pair(q):
    return [q.numerator, q.denominator]


def original_prior_accuracy_floor(tolerance=F(1, 1000)):
    """Exact minimax bound before seeing data; never a per-record NO verdict.

    A and B below are counterexample witnesses inside the inference prior,
    not calibrations or restrictions on the unknown true hardware. All
    wedges, incident beam angles and source offsets vanish. Consequently
    each interface carries the normal ray and every output is exactly zero.
    Speed, phase, glass index, screen distance and gap are invisible there.
    """
    tol = _tolerance(tolerance)
    lower = tuple(F(float(x)) for x in LO)
    upper = tuple(F(float(x)) for x in HI)
    # Prevent a changed imported box from inheriting this theorem's name.
    expected_lower = tuple(map(F, [-3.5]*3+[-18]*6+[1.3]*3+[50,2,-25,-25,-5,-5]))
    expected_upper = tuple(map(F, [3.5]*3+[18]*6+[1.8]*3+[200,15,25,25,5,5]))
    if lower != expected_lower or upper != expected_upper:
        raise ValueError('The original native prior has changed')
    midpoint = tuple((a+b)/2 for a,b in zip(lower,upper))
    a, b = list(midpoint), list(midpoint)
    for j in (3,4,5,14,15,16,17):
        a[j] = b[j] = F(0)
    for j in INVISIBLE_FLAT_COORDINATES:
        a[j], b[j] = lower[j], upper[j]
    floors = tuple(abs(x-y)/2 for x,y in zip(a,b))
    prior_radii = tuple((hi-lo)/2 for lo,hi in zip(lower,upper))
    worst_lower, worst_upper = max(floors), max(prior_radii)
    if worst_lower != F(75) or worst_upper != F(75):
        raise ArithmeticError('Sharp original-prior minimax identity failed')
    impossible = any(r > t for r,t in zip(floors,tol))
    midpoint_suffices = all(r <= t for r,t in zip(prior_radii,tol))
    return dict(schema='original_prior_uniform_accuracy_floor.v1',
        scope='worst case over all physical original-prior systems and all allowed observations',
        model='independent_axis', original_broad_prior=True, unknown_coordinates=18,
        native_names=list(NAMES), observations_read=False, per_record_decision=None,
        status=('NO_UNIFORM_GUARANTEE' if impossible else
                'UNIFORM_MIDPOINT_GUARANTEE' if midpoint_suffices else 'BOUND_INCONCLUSIVE'),
        every_case_recoverable_to_target=False if impossible else True if midpoint_suffices else None,
        target_exact=list(map(_pair,tol)),
        minimax_maximum_native_error_exact=_pair(worst_lower), minimax_bound_is_sharp=True,
        lower_bound_argument='Two identical zero records have screen distances 50 and 200; triangle inequality forces error >=75 for one.',
        upper_bound_argument='The original prior midpoint has every native-coordinate error <=75 for every allowed system.',
        coordinate_minimax_lower_bounds_exact=list(map(_pair,floors)),
        prior_midpoint_error_upper_bounds_exact=list(map(_pair,prior_radii)),
        prior_midpoint_exact=list(map(_pair,midpoint)),
        witness_A_exact=list(map(_pair,a)), witness_B_exact=list(map(_pair,b)),
        witness_output_exact=[[0,1],[0,1]],
        witnesses_are_prior_members_not_prior_restrictions=True,
        witness_physics=dict(all_wedges_zero=True, incident_ray_normal=True,
            source_on_axis=True, all_glass_indices_greater_than_one=True,
            every_propagation_length_positive=True,
            ray_unchanged_at_every_interface=True, output_zero_at_every_real_time=True),
        valid_with_zero_measurement_error=True, valid_at_every_nonnegative_noise_allowance=True,
        independent_of_sampling_times_and_count=True,
        uniform_positive_separation_margin_at_target_exists=not impossible if midpoint_suffices else False if impossible else None,
        positive_uniform_noise_guarantee_at_point001=False,
        conclusion_does_not_classify_other_records=True,
        compatible_output_contract='Upper bound uses an unrestricted estimator; the lower bound obstructs every estimator, including compatible-output ones.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
