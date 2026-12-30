"""Exact coefficient/LP accuracy accounting, without evaluating optical models.

Coefficient inclusion and any spatial transport bound remain source obligations.
The optional DAG adapter independently replays the actual generic arithmetic DAG;
optical agreement and source reconstruction belong to the caller's compiler.
"""
from fractions import Fraction as F
from copy import deepcopy

from .affine_fiber_profile_2026_09_27 import (
    interval_affine_problem, verify_interval_fiber_profile,
)
from .poly_dual import exact_rational as q

SCHEMA = 'profile_accuracy_bridge_v1_2026_09_27'


def _problem(problem):
    return interval_affine_problem(problem['beta'], problem['matrix'],
        problem['targets'], problem['affine_bounds'], problem['allowances'],
        row_ids=problem['row_ids'])


def coefficient_accuracy(problem):
    """Exact full-hardware row radii about the interval coefficient midpoint.

    These radii measure coefficient-family variation; they are not extra errors
    to subtract from an already verified interval-fiber certificate.
    """
    p = _problem(problem)
    magnitude = tuple(max(abs(lo), abs(hi)) for lo, hi in p['affine_bounds'])
    rows = tuple((b[1]-b[0])/2 + sum(
        ((hi-lo)*m/2 for (lo, hi), m in zip(A, magnitude)), F(0))
        for b, A in zip(p['beta'], p['matrix']))
    radius = max(rows)
    return dict(problem_fingerprint=p['fingerprint'],
        affine_magnitude_bounds=magnitude, coefficient_row_radii=rows,
        coefficient_radius=radius, coefficient_diameter=2*radius,
        midpoint_beta=tuple((lo+hi)/2 for lo, hi in p['beta']),
        midpoint_matrix=tuple(tuple((lo+hi)/2 for lo, hi in A) for A in p['matrix']),
        coefficient_inclusion_is_external_hypothesis=True)


def certify_profile_accuracy(problem, certificate, *, spatial_error=0,
        profile_threshold=0, requested_gap=None):
    """Replay a real interval LP and transport its common witness by Omega.

    The profile is max_i(|row_i|-allowance_i)_+, so threshold t means the
    final row tolerances allowance_i+t. Existing allowances are not charged
    again. For direct whole-cell coefficient intervals use spatial_error=0.
    For center intervals supply a proved same-hardware spatial bound Omega.
    No coefficient radius is added: the interval LP has already included it.
    """
    p = _problem(problem)
    if not verify_interval_fiber_profile(p, certificate):
        raise ValueError('Interval-fiber certificate does not verify against the actual problem')
    omega, threshold = q(spatial_error), q(profile_threshold)
    epsilon = None if requested_gap is None else q(requested_gap)
    if omega < 0 or threshold < 0 or (epsilon is not None and epsilon < 0):
        raise ValueError('Spatial error, threshold and requested gap must be nonnegative')
    lower, upper = q(certificate['lower_bound']), q(certificate['upper_bound'])
    gap = upper-lower
    if gap < 0:
        raise ValueError('Invalid verified interval gap')
    cell_lower, cell_upper = max(F(0), lower-omega), upper+omega
    verdict = ('excluded_at_declared_row_tolerances' if cell_lower > threshold else
        'uniform_formula_fit' if cell_upper <= threshold else 'unresolved')
    return dict(schema=SCHEMA, problem_fingerprint=p['fingerprint'],
        row_ids=p['row_ids'], affine_bounds=p['affine_bounds'],
        coefficient_accuracy=coefficient_accuracy(p),
        interval_profile_lower=lower, interval_profile_upper=upper,
        actual_verified_gap=gap, requested_gap=epsilon,
        requested_gap_certified=None if epsilon is None else gap <= epsilon,
        spatial_error=omega, cell_profile_lower=cell_lower,
        cell_profile_upper=cell_upper, profile_threshold=threshold,
        effective_row_tolerances=tuple(v+threshold for v in p['allowances']),
        upper_affine_witness=tuple(map(q, certificate['upper_affine_witness'])),
        same_witness_valid_for_all_rows=True,
        same_witness_valid_across_declared_spatial_domain=True,
        coefficient_error_already_in_interval_certificate=True,
        additional_coefficient_error_charged=F(0),
        spatial_inclusion_must_be_proved_by_caller=True,
        coefficient_inclusion_must_be_proved_by_caller=True,
        physical_existence_proved=False, verdict=verdict,
        optical_record_evaluations=0, actual_optical_graph_contracted=False)


def verify_profile_accuracy(problem, certificate, proof, *, spatial_error=0,
        profile_threshold=0, requested_gap=None):
    """Reconstruct every numerical bound from caller-owned LP and gate inputs."""
    try:
        return proof == certify_profile_accuracy(problem, certificate,
            spatial_error=spatial_error, profile_threshold=profile_threshold,
            requested_gap=requested_gap)
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, AttributeError):
        return False


def transport_affine_rows(problem, row_errors):
    """Expand beta by proved rowwise same-hardware spatial errors.

    For every q,z the row discrepancy may depend on BOTH q and z. Inclusion
    for each such pair suffices; one common coefficient realization for all z
    is not assumed. The subsequent interval LP receives the whole error and
    needs no additional scalar Omega correction.
    """
    p = _problem(problem)
    errors = tuple(map(q, row_errors))
    if len(errors) != len(p['targets']) or any(e < 0 for e in errors):
        raise ValueError('One nonnegative exact spatial error per row is required')
    transported = interval_affine_problem(
        tuple((lo-e, hi+e) for (lo, hi), e in zip(p['beta'], errors)),
        p['matrix'], p['targets'], p['affine_bounds'], p['allowances'],
        row_ids=p['row_ids'])
    return dict(schema='transport_affine_rows_v1_2026_09_27',
        base_problem_fingerprint=p['fingerprint'], row_errors=errors,
        problem=transported, row_error_hypotheses_checked=False,
        row_errors_may_depend_on_affine_hardware=True,
        extra_scalar_spatial_error_to_charge=F(0))


def certify_transported_profile(problem, row_errors, certificate, *,
        profile_threshold=0, requested_gap=None):
    """Replay the LP on the actual expanded rows, with no second error charge."""
    transport = transport_affine_rows(problem, row_errors)
    accuracy = certify_profile_accuracy(transport['problem'], certificate,
        spatial_error=0, profile_threshold=profile_threshold,
        requested_gap=requested_gap)
    return dict(schema='transported_profile_accuracy_v1_2026_09_27',
        transport=transport, accuracy=accuracy,
        row_error_hypotheses_checked=False, physical_existence_proved=False)


def verify_transported_profile(problem, row_errors, certificate, proof, *,
        profile_threshold=0, requested_gap=None):
    try:
        return proof == certify_transported_profile(problem, row_errors, certificate,
            profile_threshold=profile_threshold, requested_gap=requested_gap)
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, AttributeError):
        return False


def problem_from_evaluation(dag, inputs, evaluation, row_outputs, targets,
        affine_bounds, allowances=None, *, row_ids=None, bits=None):
    """Bind caller-owned row names to a freshly verified generic DAG evaluation.

    row_outputs is ((beta_name,(A0_name,...,A3_name)),...). Names may be
    reused across rows/columns, but their caller-owned ordering is retained.
    The actual optical interpretation of this DAG is deliberately not inferred.
    """
    from .center_expression_arithmetic_2026_09_27 import (
        verify_evaluation, dag_fingerprint,
    )
    if not verify_evaluation(dag, inputs, evaluation, bits=bits):
        raise ValueError('Arithmetic certificate does not verify against actual DAG and inputs')
    if evaluation['status'] != 'ready':
        raise ValueError('Unresolved arithmetic does not supply coefficient intervals')
    rows = tuple((beta, tuple(A)) for beta, A in row_outputs)
    outputs = evaluation['output_intervals']
    if (not rows or any(len(A) != 4 for _, A in rows) or
        any(not isinstance(name, str) or name not in outputs
            for beta, A in rows for name in (beta,)+A)):
        raise ValueError('Declared coefficient rows need one beta and four named DAG outputs')
    problem = interval_affine_problem(tuple(outputs[beta] for beta, _ in rows),
        tuple(tuple(outputs[name] for name in A) for _, A in rows),
        targets, affine_bounds, allowances, row_ids=row_ids)
    return dict(schema='verified_dag_affine_rows_v1_2026_09_27',
        dag_fingerprint=dag_fingerprint(dag), row_outputs=rows,
        evaluation_certificate=deepcopy(evaluation), problem=problem,
        arithmetic_evaluation_verified=True, optical_source_binding_verified=False,
        physical_existence_proved=False)


def verify_problem_from_evaluation(dag, inputs, proof, row_outputs, targets,
        affine_bounds, allowances=None, *, row_ids=None, bits=None):
    """Reject foreign DAG/input/row mappings by actual reconstruction and replay."""
    try:
        return proof == problem_from_evaluation(dag, inputs,
            proof['evaluation_certificate'], row_outputs, targets, affine_bounds,
            allowances, row_ids=row_ids, bits=bits)
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, AttributeError):
        return False
