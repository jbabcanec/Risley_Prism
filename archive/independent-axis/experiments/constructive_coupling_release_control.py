"""Exact Fourier-orbit controls, without generating any optical record."""
import json
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.constructive_coupling_release import (
    phase_orbit_certificate, finite_split_mismatch,
    fundamental_tangent_projection_certificate)
from risley_lattice.constructive_rotor_tolerances import (
    rotor_mismatch_bound, conditioning_certificate, serializable)


def main():
    identities=phase_orbit_certificate()
    assert identities['maximum_phase_quadratic_factor']==8
    # D=1 is a unit coefficient input, not a claimed optical signal envelope.
    # Compare the previous all-design perturbation estimate with the exact
    # new phase transfer at a fixed, declared finite phase discrepancy.
    phase=F(1,100000)
    radius=F(1,2000)
    new=finite_split_mismatch(nonconstant_chebyshev_norm=1,speed_error_hz=0,
                             midpoint_phase_error_rad=phase,
                             estimated_speed_radius_hz=radius)
    old=rotor_mismatch_bound(0,phase)/conditioning_certificate(radius)['singular_min_lower']
    assert new['phase_term']==F(1,1250000000)
    assert old/new['phase_term']>480000
    # The tangent bound is separate: it costs a substantial operator-norm
    # factor and is NOT silently substituted into the old shape certificate.
    tangent=fundamental_tangent_projection_certificate()
    assert tangent['projected_tangent_singular_min_lower']>0
    assert tangent['oblique_coefficient_operator_norm_upper']<51
    report=dict(scope='Finite structural readout lemma; no practical full18 closure claimed',
                phase_orbit_identities=identities,
                unit_norm_phase_case=dict(midpoint_phase_error=phase,
                                          estimated_speed_radius_hz=radius,
                                          old_coefficient_bound=old,new_bound=new,
                                          old_to_new_bound_ratio=old/new['phase_term']),
                optional_tangent_projection=tangent,
                optical_record_evaluations=0,
                old_hashed_certificates_changed=False,
                remaining=['compose split phase/frequency recursion with revised shape readout',
                           'bound nonlinear phase term on an invariant joint neighborhood',
                           'certify initializer entry and useful noise on that neighborhood'])
    target=ROOT/'experiments/results/constructive_tolerances_2026_09_22/coupling_release.json'
    target.write_text(json.dumps(serializable(report),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(phase_derivatives_annihilated=35*3,
                         unit_coefficient_old_phase_bound=float(old),
                         unit_coefficient_new_phase_bound=float(new['phase_term']),
                         phase_bound_improvement=float(old/new['phase_term']),
                         optional_tangent_noise_norm=float(tangent['oblique_coefficient_operator_norm_upper']),
                         optical_record_evaluations=0,report=str(target)),indent=2))


if __name__=='__main__':
    main()
