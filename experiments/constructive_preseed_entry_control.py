"""Finite data-derived normal-cubic preseed entry, using coefficient boxes.

No optical observation record is evaluated or fitted. The normal inverse is
applied to arbitrary coefficient inputs in the proved tube; unknown sources
and beam incidences are covered by interval derivative bounds.
"""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

from fractions import Fraction as F
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.ivx import IvDual, MarginError
from risley_lattice.certify_physical_jet import interval_cubic_jet
from risley_lattice.physical_jet import CUBIC_POWERS
from risley_lattice.constructive_tail_bounds import (optical_taylor_tail_box,
                                                     _Series, _axis_series)
from normal_cubic_tolerances_control import (INPUT_POWERS, INPUT_CAPS, exact,
    endpoints, segment, ratios, quintic, propagated_readout,
    absolute_gradient_bounds, upward_float)


def _bound_sum(terms):
    result = exact(0)
    for a, b in terms:
        result += exact(a) * exact(b)
    return endpoints(result)[1]


def _abs_bound(value):
    return max(abs(x) for x in endpoints(value))


def _coefficient_duals(midpoint, radius, K):
    values = []
    for j, (m, r) in enumerate(zip(midpoint, radius)):
        value = IvDual.const(m, K, r)
        value.gm[j, 0] = 1.
        values.append(value)
    return values[:3], dict(zip(INPUT_POWERS[3:], values[3:]))


def _root_partials(midpoint, radius, root_interval):
    linear, cubic = _coefficient_duals(midpoint, radius, 9)
    _, u, v, _ = ratios(linear, cubic)
    n = segment(*root_interval, K=9)
    n.gm[8, 0] = 1.
    p = quintic(n, u, v)
    slope = IvDual.const(p.gm[8], 1, p.gr[8])
    slope_hi = endpoints(slope)[1]
    assert slope_hi < 0, 'Quintic slope does not remain strictly negative'
    partials = [IvDual.const(p.gm[j], 1, p.gr[j]) for j in range(8)]
    return slope, partials


def _anchored_readout(linear, cubic, last_index, shape_center, outer_radii, margins=None):
    """Derivative enclosure on the normal inverse's hardware-domain tube.

    A value intersection uses identities satisfied by the exact selected
    coefficient inverse while its hardware output is in the declared box.
    It never narrows a derivative interval. The continuation proof below
    shows that no output can reach the boundary of this bootstrap box.
    """
    K=last_index.K
    known = [exact(c, F(float(r))*F(9,10), K=K)
             for c, r in zip(shape_center[:8], outer_radii[:8])]
    aa, nn, dd, gg = known[:3], known[3:6], known[6], known[7]
    cc = [n-1 for n in nn]
    LL = [dd+2*gg+3/nn[1]+3/nn[2], dd+gg+3/nn[2], dd]
    BB = [a*c for a,c in zip(aa,cc)]

    def remember(name,value):
        if margins is not None:
            lo,hi=endpoints(value)
            margins[name]=dict(interval=[lo,hi],absolute_lower=min(abs(lo),abs(hi)) if lo*hi>0 else 0.)
        return value

    def anchor(value, proved_range):
        lo, hi = endpoints(value)
        bound_lo, bound_hi = endpoints(proved_range)
        lo, hi = max(lo,bound_lo), min(hi,bound_hi)
        assert lo <= hi, 'Empty hardware identity intersection'
        narrow = segment(lo,hi,K=value.K)
        narrow.gm, narrow.gr = value.gm.copy(), value.gr.copy()
        return narrow

    s,u,v,w = ratios(linear,cubic)
    for j,l in enumerate(linear):
        remember('linear_coefficient_'+str(j+1),l)
    last_index = anchor(last_index,nn[2])
    contrast = last_index-1
    k = last_index*last_index-last_index+1
    known_k = nn[2]*nn[2]-nn[2]+1
    s = anchor(s, known_k/(2*cc[2]*cc[2]*dd*dd))
    remember('positive_self_cubic_ratio',s)
    remember('last_glass_contrast',contrast)
    den2 = anchor(u*k+2*contrast, cc[2]*(3*nn[2]+1)*dd/LL[1])
    remember('second_lever_ratio_denominator',den2)
    ratio2 = anchor(contrast*(3*last_index+1)/den2,LL[1]/dd)
    distance = anchor((k/(2*contrast*contrast*s)).sqrt(),dd)
    remember('positive_distance',distance)
    gap = anchor(distance*(ratio2-1)-3/last_index,gg)
    den1 = anchor(2+k*w/(contrast*s),(3*nn[2]+1)*dd/LL[0])
    remember('first_lever_ratio_denominator',den1)
    ratio1 = anchor((3*last_index+1)/den1,LL[0]/dd)
    middle_plate = anchor(distance*(ratio1+1-2*ratio2)+3/last_index,3/nn[1])
    remember('middle_glass_denominator',middle_plate)
    middle_index = anchor(3/middle_plate,nn[1])
    levers = [anchor(ratio1*distance,LL[0]),anchor(ratio2*distance,LL[1]),distance]
    b = [anchor(l/lever,bb) for l,lever,bb in zip(linear,levers,BB)]
    for j,(lever,bb) in enumerate(zip(levers,b)):
        remember('lever_'+str(j+1),lever)
        remember('wedge_contrast_product_'+str(j+1),bb)
    m1 = anchor(distance+2*gap+3/(middle_index*middle_index*middle_index)
                +3/(last_index*last_index*last_index),
                dd+2*gg+3/(nn[1]*nn[1]*nn[1])+3/(nn[2]*nn[2]*nn[2]))
    k1 = anchor(2*cubic[(3,0,0)]/(linear[0]*b[0]*b[0])-m1/levers[0],
                nn[0]/(cc[0]*cc[0]))
    remember('positive_first_glass_ratio',k1)
    remember('first_glass_square_root_argument',4*k1+1)
    first_index = anchor((2*k1+1+(4*k1+1).sqrt())/(2*k1),nn[0])
    glass = [first_index,middle_index,last_index]
    amplitudes = [anchor(bb/(n-1),a) for bb,n,a in zip(b,glass,aa)]
    return amplitudes+glass+[distance,gap]


def readout_tube_certificate(normal_midpoint, normal_radius, coefficient_errors,
                             shape_center, inner_radii, outer_radii):
    """Uniform inverse displacement from each matching NORMAL hardware point.

    The exact normal identity supplies P(n3_true,Cnormal)=0. A derivative
    bound over the coefficient tube gives existence by IVT within h of
    n3_true; the implemented data root isolation uses the same fixed global
    interval for every tuple, not the unknown comparison root.
    """
    radius = np.array([_bound_sum([(1., r), (1., e)])
                       for r, e in zip(normal_radius, coefficient_errors)])
    fixed_root_interval = [F(1599, 1000), F(1601, 1000)]
    slope, partials = _root_partials(normal_midpoint, radius, fixed_root_interval)
    residual = _bound_sum([(_abs_bound(p), e) for p, e in zip(partials, coefficient_errors)])
    root_displacement = endpoints(2 * exact(residual) / (-slope))[1]
    true_root = exact(shape_center[5], inner_radii[5])
    root_interval = endpoints(true_root + exact(0, root_displacement))
    assert F(root_interval[0]) > fixed_root_interval[0], 'Quintic root tube reaches the lower fixed endpoint'
    assert F(root_interval[1]) < fixed_root_interval[1], 'Quintic root tube reaches the upper fixed endpoint'
    # The factor2 leaves strict endpoint signs; derivative sign gives global
    # uniqueness in the declared fixed interval, independent of true n3.
    slope, partials = _root_partials(normal_midpoint, radius, root_interval)
    implicit = segment(*root_interval, K=8)
    for j, p in enumerate(partials):
        derivative = -p / slope
        implicit.gm[j], implicit.gr[j] = derivative.vm, derivative.vr
    linear, cubic = _coefficient_duals(normal_midpoint, radius, 8)
    margins={}
    output = _anchored_readout(linear,cubic,implicit,shape_center,outer_radii,margins)
    gradient = [absolute_gradient_bounds(value) for value in output]
    error_bounds = [_bound_sum(zip(row, coefficient_errors)) for row in gradient]
    # A first exit would contradict this displacement bound. Positive
    # hardware contrasts/lengths and the nonzero quintic slope allow local
    # continuation at every point before exit, completing the path.
    for r,e,o in zip(inner_radii[:8],error_bounds,outer_radii[:8]):
        assert F(_bound_sum([(1.,r),(1.,e)])) < F(float(o))*F(9,10), 'Hardware continuation reaches bootstrap boundary'
    linear9,cubic9=_coefficient_duals(normal_midpoint,radius,9)
    arithmetic_root_interval=endpoints(segment(*root_interval)+exact(0,F(1,10**12)))
    n9=segment(*arithmetic_root_interval,K=9)
    n9.gm[8,0]=1.
    root_sensitive=_anchored_readout(linear9,cubic9,n9,shape_center,outer_radii)
    root_error_gains=[_abs_bound(IvDual.const(x.gm[8],1,x.gr[8])) for x in root_sensitive]
    return dict(fixed_data_root_interval_exact=list(map(str, fixed_root_interval)),
                uniform_quintic_slope=endpoints(slope),
                root_displacement_from_matching_normal_index_upper=root_displacement,
                root_enclosure_for_entire_family=root_interval,
                matching_normal_hardware_error_upper=error_bounds,
                absolute_readout_derivative_upper=gradient,
                root_argument_error_gain_upper=root_error_gains,
                root_argument_gain_valid_interval=arithmetic_root_interval,
                arithmetic_branch_margins=margins,
                readout_value_enclosures=[endpoints(value) for value in output],
                normal_coefficient_midpoint=normal_midpoint.tolist(),
                normal_coefficient_radius=normal_radius.tolist(),
                coefficient_error_upper=list(map(float, coefficient_errors)),
                root_isolated_from_data_in_fixed_interval=True,
                hardware_continuation_bootstrap_outer_fraction_exact='9/10',
                hardware_continuation_no_exit_certified=True,
                true_parameters_used_by_initializer=False)


def prepare_family(center, outer_radii, *, fraction=F(1, 32), beam_radius=F(1, 10**7)):
    # All declared values are exact binary or explicit rational enclosures.
    # Hardware/source inner radii are strict positive fractions of outer.
    inner = np.array([float(F(float(r)) * fraction) for r in outer_radii])
    inner[10:] = upward_float(beam_radius)
    assert np.all(inner > 0) and np.all(inner < outer_radii)
    normal_radii = inner.copy()
    normal_radii[8:] = 0.
    normal_center = center.copy()
    normal_center[8:] = 0.
    cm, cr, _, _, _ = interval_cubic_jet(normal_center, normal_radii)
    full_cm, full_cr, jm, jr, _ = interval_cubic_jet(center, inner)
    indices = [CUBIC_POWERS.index(p) for p in INPUT_POWERS]
    midpoint, radius = cm[0, indices], cr[0, indices]
    beam_errors = []
    for index in indices:
        # At sigma=0 odd coefficients are EXACTLY source independent.
        # Integrate only sigma_x while hardware and actual px stay fixed.
        j = IvDual.const(jm[index, 10], 1, jr[index, 10])
        beam_errors.append(_bound_sum([(_abs_bound(j), inner[10])]))
    constants = [_abs_bound(IvDual.const(full_cm[axis, 0], 1, full_cr[axis, 0]))
                 for axis in range(2)]
    return dict(center=center, outer_radii=outer_radii, inner_radii=inner,
                normal_midpoint=midpoint, normal_radius=radius,
                unknown_beam_coefficient_error_upper=beam_errors,
                zero_wedge_constant_abs_upper=constants,
                family_fraction_exact=str(fraction), beam_radius_exact=str(beam_radius))


def polynomial_energy_bound(family, epsilon, tail, singular_min):
    """Bound full quartic Chebyshev norm, hence its nonconstant part.

    Uniform coefficient bounds at tau=0 control the degree4 polynomial
    after subtracting its zero-wedge constant. Thus an uncertain source
    offset cannot dominate the nonconstant coefficient norm. Normalized
    tensor Chebyshev polynomials are orthonormal in product arcsine measure,
    so their coefficient norm is at most the uniform polynomial bound.
    This argument requires no actual or assumed rotor frequencies. No samples.
    """
    center, radii = family['center'], family['inner_radii']
    params = [IvDual.const(c, 0, r) for c, r in zip(center, radii)]
    tau = _Series([IvDual.const(0., 0),IvDual.const(1.,0)]
                  +[IvDual.const(0., 0)]*4)
    rotors = [IvDual.const(0., 0, 1.) for _ in range(3)]
    outputs=[_axis_series(params,tau,rotors,axis,{}) for axis in range(2)]
    polynomial_abs=[_bound_sum([(_abs_bound(out.c[j]),epsilon**j) for j in range(1,5)])
                    for out in outputs]
    result=polynomial_abs.copy()
    return polynomial_abs, result


def entry_case(family, *, epsilon, effective_record_error=F(0),
               estimated_speed_radius=F(1, 2000)):
    """Certify seed entry given a hard rotor/noise/arithmetic input bound.

    effective_record_error excludes the optical Taylor tail, which this
    routine proves. It includes sample error and design mismatch times the
    nonconstant normalized-Chebyshev norm. Estimated speeds must lie within
    estimated_speed_radius of (3.1,1.2,.1), in the correct fixed order/sign
    chart. Rotor estimation itself is not silently certified here.
    """
    epsilon = F(epsilon)
    assert epsilon.denominator & (epsilon.denominator-1) == 0
    singular_min = 1 - 522 * estimated_speed_radius
    assert singular_min > 0
    tail = optical_taylor_tail_box(family['center'], family['inner_radii'], float(epsilon))
    rho = max(tail['fourth_order_remainder_abs_bound'])
    effective = exact(rho) + exact(effective_record_error)
    coeff_errors = []
    for cap, power, beam in zip(INPUT_CAPS, INPUT_POWERS,
                                family['unknown_beam_coefficient_error_upper']):
        projected = cap * effective / exact(singular_min * epsilon**sum(power))
        coeff_errors.append(endpoints(projected + exact(beam))[1])
    report = dict(epsilon_exact=str(epsilon),
                  effective_record_error_exact=str(effective_record_error),
                  estimated_speed_radius_exact=str(estimated_speed_radius),
                  polynomial_design_singular_min_exact=str(singular_min),
                  optical_tail_abs_upper=rho,
                  unknown_beam_coefficient_error_upper=family['unknown_beam_coefficient_error_upper'],
                  selected_coefficient_error_upper=coeff_errors,
                  rotor_error_estimation_certified=False)
    try:
        readout = readout_tube_certificate(family['normal_midpoint'], family['normal_radius'],
                                           coeff_errors, family['center'], family['inner_radii'],family['outer_radii'])
        seed_radii = []
        for actual_radius, error in zip(family['inner_radii'][:8],
                                        readout['matching_normal_hardware_error_upper']):
            seed_radii.append(_bound_sum([(1., actual_radius), (1., error)]))
        source_error = endpoints(25 * effective / exact(singular_min))[1]
        seed_radii += [_bound_sum([(1., c), (1., source_error)])
                       for c in family['zero_wedge_constant_abs_upper']]
        # Unknown beam coordinates are zero only in the proposal.
        seed_radii += [0., 0.]
        ratios_to_outer = [endpoints(exact(r)/exact(o))[1]
                           for r, o in zip(seed_radii, family['outer_radii'])]
        physical_abs, energy = polynomial_energy_bound(family, epsilon, tail, singular_min)
        report.update(status='CERTIFIED_ENTRY' if max(ratios_to_outer)<1 else 'OUTSIDE_CERTIFIED_BOX',
                      readout=readout, seed_radius_about_declared_center_upper=seed_radii,
                      seed_to_outer_radius_ratios_upper=ratios_to_outer,
                      max_seed_to_outer_radius_ratio_upper=max(ratios_to_outer),
                      quartic_minus_zero_wedge_constant_abs_upper=physical_abs,
                      quartic_nonconstant_chebyshev_norm_upper=energy,
                      source_seed='observed degree4-projected monomial constant, separately per axis',
                      beam_seed='zero proposal, then both beam coordinates are released',
                      hardware_seed='observed odd coefficients, unique quintic root in the fixed interval, explicit readout',
                      interval_tail_scope=tail['scope'])
    except (AssertionError, MarginError) as exc:
        report.update(status='INCONCLUSIVE', reason=str(exc))
    return report


def rounded_seed_entry(case, family, *, root_error=F(1,10**20),
                       shape_evaluation_error=F(1,10**12)):
    """A budget for validated numerical root/readout execution, not its proof.

    Projection/input-coefficient arithmetic must already be included in the
    effective record-error allowance. This additional gate budgets root
    isolation width and final explicit-formula evaluation/rounding error.
    """
    assert case['status']=='CERTIFIED_ENTRY'
    gain=case['readout']['root_argument_error_gain_upper']+[0.,0.,0.,0.]
    radii=[]
    for j,(base,g) in enumerate(zip(case['seed_radius_about_declared_center_upper'],gain)):
        rounding=shape_evaluation_error if j<10 else F(0)
        radii.append(_bound_sum([(1.,base),(g,root_error),(1.,rounding)]))
    ratios=[endpoints(exact(r)/exact(o))[1] for r,o in zip(radii,family['outer_radii'])]
    # Root-argument gains were enclosed conditionally on the same bootstrap
    # hardware domain. This strict margin closes the identical first-exit
    # argument along the additional tiny root-error segment.
    assert all(F(ratio)<F(9,10) for ratio in ratios[:8])
    assert max(ratios)<1
    return dict(root_error_allowance_exact=str(root_error),
                shape_evaluation_error_allowance_exact=str(shape_evaluation_error),
                seed_radius_including_execution_upper=radii,
                max_seed_to_outer_fraction_including_execution=max(ratios),
                execution_within_these_allowances_preserves_entry=True,
                actual_numerical_executor_validated_here=False)


def main():
    saved = json.loads((ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json').read_text())
    outer = saved['startup_boxes'][-1]['certificate']
    family = prepare_family(np.array(outer['center']), np.array(outer['radii']))
    # Fixed scale ladder: no optical trials and no hidden selected case.
    cases = [entry_case(family, epsilon=F(1, 2**k), effective_record_error=F(1,2**(3*k)*10**12))
             for k in (10, 12, 14, 16, 20)]
    budget_cases=[entry_case(family,epsilon=F(1,2**20),effective_record_error=F(1,2**60)*budget)
                  for budget in (F(1,10**11),F(1,4*10**10),F(1,2*10**10),F(1,10**10),F(1,10**9))]
    assert cases[-1]['status']=='CERTIFIED_ENTRY'
    assert budget_cases[1]['status']=='CERTIFIED_ENTRY'
    assert all(c['status']=='INCONCLUSIVE' for c in budget_cases[2:])
    execution_allowance=rounded_seed_entry(budget_cases[1],family)
    joint_case=entry_case(family,epsilon=F(1,2**24),effective_record_error=F(1,2**72*4*10**10))
    assert joint_case['status']=='CERTIFIED_ENTRY'
    joint_execution=rounded_seed_entry(joint_case,family)
    assert joint_execution['max_seed_to_outer_fraction_including_execution']<.88
    report = dict(scope='Finite data-derived physical preseed entry; supplied rotor error budget, not a blind rotor certificate',
                  shape_order=['alpha1','alpha2','alpha3','n1','n2','n3','d','g','px','py','sigma_x','sigma_y'],
                  family={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in family.items()},
                  normal_inverse_identity='Exact generic identities in CUBIC_CONSTRUCTIVE_INVERSE_2026_09_22.md; no source denominator',
                  cases=cases,epsilon_2m20_budget_ladder=budget_cases,
                  selected_case_execution_allowance=execution_allowance,
                  full18_composition_epsilon_2m24_case=joint_case,
                  full18_composition_epsilon_2m24_execution_allowance=joint_execution,
                  optical_record_evaluations=0, all_twelve_shape_coordinates_vary=True,
                  seed_is_computed_from_data_not_true_shape=True,
                  scale_is_analysis_only='Unscaled physical cubic formulas give identical n,d,g and epsilon times recovered alpha; initializer need not know epsilon',
                  fixed_physical_order_chart=True, numerical_root_arithmetic_error_included=False)
    output=ROOT/'experiments/results/constructive_tolerances_2026_09_22/preseed_entry.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    for case in cases:
        print(json.dumps({k:case[k] for k in ('epsilon_exact','status','reason','max_seed_to_outer_radius_ratio_upper','optical_tail_abs_upper') if k in case}))
    print(str(output))


if __name__=='__main__':
    main()
