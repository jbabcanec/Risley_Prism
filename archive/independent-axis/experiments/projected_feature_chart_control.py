"""Exact nonoptical convex-feature projection and finite-iteration controls."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from risley_lattice.projected_feature_chart import (
    project_five_features,certify_five_feature_projection,projected_feature_error_bound,
    project_enclosed_five_features,physical_feature_domain_enclosures)
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.observable_hardware_route import hardware_observables,_axis_geometry


def main():
    args=dict(gain_intercepts=(5,7,9),gain_slopes=(F(1,4),F(-1,3),0),
              constant_x_interval=(-5,5),constant_y_interval=(-3,3),wedge_sine_upper=F(1,8),
              weights=(2,3,4,5,6))
    proposals=((0,0,0,0,0),(9,-8,4,-3,2),(-10,10,5,6,-8),
               (F(1,2),1,F(11,16),F(-7,8),F(9,8)))
    certs=[project_five_features(p,**args) for p in proposals]
    assert all(c['quadratic_piece_count']<=4 and c['certificate']['projection_certified'] for c in certs)
    assert certs[0]['point']==tuple(map(F,proposals[0]))
    bad=certify_five_feature_projection(proposals[1],certs[0]['point'],**args)
    assert not bad['projection_certified'] and bad['feasible']
    # The exact maps also handle zero wedges, fixed sources, and zero slopes.
    fixed=dict(args,constant_x_interval=(2,2),constant_y_interval=(1,1),wedge_sine_upper=0)
    zero=project_five_features((9,8,7,6,5),**fixed)
    assert zero['point']==(F(2),F(1),F(0),F(0),F(0))
    four=project_five_features((F(5,2),0,2,-4,6),
        gain_intercepts=(1,2,3),gain_slopes=(1,1,1),
        constant_x_interval=(0,10),constant_y_interval=(-1,1),wedge_sine_upper=1)
    assert four['quadratic_piece_count']==4
    assert four['point']==(F(11,4),F(0),F(2),F(-4),F(23,4))
    assert four['certificate']['projection_certified']
    w=tuple(map(F,args['weights']))
    def dot(a,b):return sum((wi*x*y for wi,x,y in zip(w,a,b)),F(0))
    # Projection's stronger firm nonexpansiveness inequality, exact on all
    # control pairs. The general Hilbert-space theorem is used in the proof.
    for i,a in enumerate(certs):
        for j,b in enumerate(certs):
            dp=tuple(x-y for x,y in zip(a['point'],b['point']))
            dv=tuple(F(x)-F(y) for x,y in zip(proposals[i],proposals[j]))
            assert dot(dp,dp)<=dot(dp,dv)
    bound=projected_feature_error_bound(F(1,3),10,F(1,100000),32)
    assert bound['feature_coordinate_error_upper']<F(151,10**7)
    tiny=F(1,10**30)
    enclosed=project_enclosed_five_features(proposals[1],
        gain_intercept_intervals=[(F(a)-tiny,F(a)+tiny) for a in args['gain_intercepts']],
        gain_slope_intervals=[(F(b)-tiny,F(b)+tiny) for b in args['gain_slopes']],
        constant_x_offset_interval=(-tiny,tiny),constant_y_offset_interval=(-tiny,tiny),
        wedge_sine_upper=args['wedge_sine_upper'],source_halfwidth=5,weights=w)
    true_args=dict(args,constant_y_interval=(-5,5))
    exact=project_five_features(proposals[1],**true_args)
    dp=tuple(x-y for x,y in zip(enclosed['point'],exact['point']))
    assert dot(dp,dp)<=enclosed['exact_projection_error_upper']**2
    assert enclosed['exact_projection_error_upper']<F(1,10**12)
    # A degenerate enclosure returns the identical exact projection.
    collapsed=project_enclosed_five_features(proposals[1],
        gain_intercept_intervals=[(F(a),F(a)) for a in args['gain_intercepts']],
        gain_slope_intervals=[(F(b),F(b)) for b in args['gain_slopes']],
        constant_x_offset_interval=(0,0),constant_y_offset_interval=(0,0),
        wedge_sine_upper=args['wedge_sine_upper'],source_halfwidth=5,weights=w)
    assert collapsed['point']==exact['point'] and collapsed['exact_projection_error_upper']==0
    # Nonzero offset midpoint, both slope signs and a slope interval crossing
    # zero exercise the g(c0) recentering and source clipping terms. These
    # exact domains lie at different corners of the same enclosure.
    wide_alpha=[(F(x)-F(1,10),F(x)+F(1,10)) for x in (15,17,19)]
    wide_beta=[(F(x)-F(1,20),F(x)+F(1,20)) for x in args['gain_slopes']]
    wide=project_enclosed_five_features(proposals[1],
        gain_intercept_intervals=wide_alpha,gain_slope_intervals=wide_beta,
        constant_x_offset_interval=(-4,-3),constant_y_offset_interval=(1,2),
        wedge_sine_upper=F(1,8),source_halfwidth=5,weights=w)
    corner_checks=[]
    for j in range(4):
        actual=dict(gain_intercepts=tuple(v[j%2] for v in wide_alpha),
            gain_slopes=tuple(v[(j+i)%2] for i,v in enumerate(wide_beta)),
            constant_x_interval=(-4+j%2-5,-4+j%2+5),
            constant_y_interval=(1+j//2-5,1+j//2+5),
            wedge_sine_upper=F(1,8),weights=w)
        truth=project_five_features(proposals[1],**actual)
        admissible=certify_five_feature_projection(proposals[1],wide['point'],**actual)
        assert admissible['feasible']
        diff=tuple(x-y for x,y in zip(wide['point'],truth['point']))
        assert dot(diff,diff)<=wide['exact_projection_error_upper']**2
        corner_checks.append(dict(actual_domain=actual,exact_projection=truth['point'],
                                  squared_projection_difference=dot(diff,diff)))
    # Independent existing flat-geometry formulas, with exact rational
    # square roots, verify the newly enclosed affine gains and offsets.
    def sqrtq(value):
        value=F(value);a,b=isqrt(value.numerator),isqrt(value.denominator)
        assert a*a==value.numerator and b*b==value.denominator
        return F(a,b)
    sigma=F(5,13)
    glass=tuple((r*r+sigma*sigma)/(2*r) for r in (F(11,4),F(3),F(13,4)))
    shape=(F(1,100),F(-1,200),F(0))+glass+(125,8,2,-3,sigma,-sigma)
    observables=hardware_observables(shape,sqrt=sqrtq)
    physical=physical_feature_domain_enclosures(observables['free_coordinates'])
    g0=_axis_geometry(glass,125,8,F(5,12),0,sqrt=sqrtq)['leading_gains']
    g1=_axis_geometry(glass,125,8,F(5,12),1,sqrt=sqrtq)['leading_gains']
    slopes=tuple(b-a for a,b in zip(g0,g1))
    offsets=tuple(c-p for c,p in zip(observables['constants'],shape[8:10]))
    for expected,(lo,hi) in zip(g0,physical['gain_intercept_intervals']):
        assert lo<=expected<=hi
    for expected,(lo,hi) in zip(slopes,physical['gain_slope_intervals']):
        assert lo<=expected<=hi
    for expected,key in zip(offsets,('constant_x_offset_interval','constant_y_offset_interval')):
        assert physical[key][0]<=expected<=physical[key][1]
    flat_inner=project_enclosed_five_features(proposals[1],**physical,
                                             wedge_sine_upper=F(1,80),weights=w)
    flat_actual=dict(gain_intercepts=g0,gain_slopes=slopes,
        constant_x_interval=(offsets[0]-5,offsets[0]+5),
        constant_y_interval=(offsets[1]-5,offsets[1]+5),
        wedge_sine_upper=F(1,80),weights=w)
    flat_exact=project_five_features(proposals[1],**flat_actual)
    assert certify_five_feature_projection(proposals[1],flat_inner['point'],**flat_actual)['feasible']
    flat_difference=tuple(x-y for x,y in zip(flat_inner['point'],flat_exact['point']))
    assert dot(flat_difference,flat_difference)<=flat_inner['exact_projection_error_upper']**2
    generic_free=(F(13,10),F(3,2),F(1.8),125,8,F(5,12),F(-1,4))
    generic_domain=physical_feature_domain_enclosures(generic_free)
    generic=project_enclosed_five_features((50,-30,1,-2,3),**generic_domain,
                                          wedge_sine_upper=F(1,80))
    assert generic['exact_projection_error_upper']<F(1,10**12)
    paths=['risley_lattice/projected_feature_chart.py','experiments/projected_feature_chart_control.py']
    report=dict(status='PASS',scope='Nonoptical exact rational affine-gain polytope',
        projections=certs,zero_wedge_fixed_source_projection=zero,
        genuine_four_piece_projection=four,
        invalid_optimality_proposal_refused=True,firm_nonexpansiveness_controls_passed=True,
        conditional_iteration_bound=bound,physical_contraction_constant_proved_here=False,
        enclosed_gain_projection=enclosed,collapsed_enclosure_exact=True,
        nonzero_offset_gain_enclosure=wide,enclosed_domain_corner_checks=corner_checks,
        physical_affine_gain_and_offset_identities_exact=True,
        rational_flat_geometry_free=observables['free_coordinates'],
        rational_flat_geometry_projection=flat_inner,
        generic_algebraic_geometry_free=generic_free,generic_algebraic_projection=generic,
        algebraic_gain_execution_via_enclosures=True,optical_record_evaluations=0,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    out=ROOT/'experiments/results/constructive_turbo_2026_09_22/projected_features.json'
    out.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(status='PASS',projection_fixtures=6,maximum_scalar_pieces=4,
                         enclosed_domain_corner_checks=len(corner_checks),
                         exact_vertex_certificates=True,optical_record_evaluations=0)))


if __name__=='__main__':main()
