"""Independent exact replay of three saved exterior statements.

No optical forward or derivative evaluations are performed. Rational checks
replay source hashes, fixed box endpoints, signed projections, and the scalar
consequences. Optical enclosures retain their stated interval-library contract.
"""
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import numpy as np
import mpmath as mp

HERE = Path(__file__).resolve().parent
FULL = HERE.parents[1]
LOCAL = FULL / 'continuation_2026_10_12' / 'curvature_certificate'
ETA = Q(1, 100000000)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dyadic(x):
    return Q.from_float(float(x))


def record_q(x):
    return Q(x['numerator'], x['denominator'])


def mp_endpoint(x):
    sign, mantissa, exponent, bits = x
    assert bits >= 0
    result = Q(mantissa) * (Q(2) ** exponent)
    return -result if sign else result


def check_global_guard(nominal):
    path = HERE / 'data_structural_certificate.json'
    saved = json.loads(path.read_text())
    for name, expected in saved['input_sha256'].items():
        source = (FULL / name if name.startswith('theory/') else
                  LOCAL / name if name.endswith('.npz') else HERE / name)
        assert digest(source) == expected, name
    assert Q(saved['eta_exact']) == ETA
    guard = saved['last_prism_global_guard']
    mu = Q(guard['mu_exact'])
    tlo, thi = Q(guard['tan18_lower_exact']), Q(guard['tan18_upper_exact'])
    mp.iv.dps = 90
    tangent = mp.iv.tan(mp.iv.pi / 10)
    assert tlo <= mp_endpoint(tangent._mpi_[0])
    assert thi >= mp_endpoint(tangent._mpi_[1])
    assert 0 < tlo <= thi < Q(13, 40)
    low, high = nominal['center_value_lo'], nominal['center_value_hi']
    amplitude = [max(abs(dyadic(a)), abs(dyadic(b))) + ETA for a, b in zip(low, high)]
    squares = [thi**2 * (amplitude[2*k]**2 + amplitude[2*k+1]**2) for k in range(200)]
    c = 50 - 53*mu
    slack = [c*c - a for a in squares]
    assert 0 < mu < 1 and c > 0 and min(slack) > 0
    assert c == Q(guard['C_mu_exact'])
    assert min(slack) == Q(guard['minimum_polynomial_slack_exact'])
    assert mu*Q(32, 45) == Q(guard['source_transport_determinant_lower_exact'])
    next_mu = mu + Q(guard['grid_step_exact'])
    assert (50 - 53*next_mu)**2 <= max(squares)
    for axis, cut in enumerate(saved['constant_record_exclusion']['channel_certificates']):
        width = dyadic(low[2*cut['high_sample']+axis]) - dyadic(high[2*cut['low_sample']+axis])
        assert width == Q(cut['record_range_lower_exact'])
        assert width/2 == Q(cut['constant_record_minimax_residual_lower_exact']) > ETA
    maximum = max(max(abs(dyadic(a)), abs(dyadic(b))) for a, b in zip(low, high))
    assert maximum == Q(saved['absolute_tail_spectral_vacuity']['nominal_record_max_abs_upper_exact']) < 17000
    return {'passed': True, 'samples': 200, 'mu_exact': str(mu), 'tan18_lower': tlo}


def check_upstream_obstruction(nominal, tan18_lower):
    saved = json.loads((HERE / 'upstream_exposure_obstruction.json').read_text())
    assert digest(HERE / 'upstream_exposure_obstruction.py') == saved['source_sha256']
    assert digest(LOCAL / 'interval_optics_enclosures.npz') == saved['cache_sha256']
    assert saved['complete_record_compatible'] is False
    assert Q(saved['critical_ratio_exact']) == 0 and saved['critical_prism'] == 2
    for name, endpoints in saved['other_strict_physical_guards'].items():
        assert 0 < Q(endpoints['lower']) <= Q(endpoints['upper']), name
    assert Q(1, 5) < tan18_lower and Q(8, 25) < tan18_lower
    assert 0 < Q(saved['u2']['lower']) <= Q(saved['u2']['upper']) < tan18_lower
    assert 50 < Q(saved['distance']['lower']) <= Q(saved['distance']['upper']) < 200
    # tan(25 degrees) > 25*pi/180 > 5/12 > 2/5, using pi>3.
    assert Q(2, 5) < Q(5, 12)
    low, high = nominal['center_value_lo'], nominal['center_value_hi']
    rejection = dyadic(low[0]) - min(dyadic(v) for v in high[0::2])
    assert rejection == Q(saved['full_record_residual_lower_exact']) > ETA
    assert dyadic(saved['full_record_residual_lower_display']) <= rejection
    return {'passed': True, 'full_record_residual_lower_exact': str(rejection),
            'scope': 'Saved guard replay and reviewed algebra; a one-sample obstruction only'}


def exact_projection(lam, low, high):
    """Signed interval sum using exact dyadic fractions, independent of NumPy reduction."""
    a, b = np.asarray(low).reshape(400, -1), np.asarray(high).reshape(400, -1)
    assert a.shape == b.shape and np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    assert np.all(a <= b)
    outlo, outhi = [], []
    for j in range(a.shape[1]):
        lo = hi = Q(0)
        for k, coefficient in enumerate(lam):
            aa, bb = dyadic(a[k, j]), dyadic(b[k, j])
            lo += coefficient*(aa if coefficient >= 0 else bb)
            hi += coefficient*(bb if coefficient >= 0 else aa)
        outlo.append(lo)
        outhi.append(hi)
    return outlo, outhi


def check_neighborhood(nominal):
    saved = json.loads((HERE / 'closest_rival_exclusion.json').read_text())
    for name, expected in saved['source_sha256'].items():
        assert digest(FULL / Path(name)) == expected, name
    assert record_q(saved['observation_allowance']) == ETA
    radius = record_q(saved['native_radius_before_prior_intersection'])
    assert radius == Q(1, 1000)
    assert saved['status'] == 'EXCLUDED' and saved['prior_containment_exact']
    arrays = np.load(HERE / 'closest_rival_optical_enclosures.npz', allow_pickle=False)
    theta = arrays['candidate']
    assert theta.shape == (18,)
    for j, box in enumerate(saved['box']):
        c = record_q(box['center'])
        lo, hi = record_q(box['lower']), record_q(box['upper'])
        pl, ph = record_q(box['prior_lower']), record_q(box['prior_upper'])
        assert c == dyadic(theta[j]) == dyadic(saved['candidate_exact_binary64'][j])
        assert pl <= lo <= c <= hi <= ph
        assert lo == max(c-radius, pl) and hi == min(c+radius, ph)
    # One speed interval is disjoint from the original optical witness box.
    assert any(record_q(saved['box'][j]['upper']) < c-radius or
               record_q(saved['box'][j]['lower']) > c+radius
               for j, c in enumerate((Q(1, 20), Q(7, 20), Q(49, 20))))
    assert all(dyadic(guard['lower']) > 0 for guard in saved['physical_guard_minima'].values())
    assert np.array_equal(arrays['target_lower'], nominal['center_value_lo'])
    assert np.array_equal(arrays['target_upper'], nominal['center_value_hi'])
    lam = [dyadic(v) for v in arrays['lambda']]
    assert len(lam) == 400
    # Residual projection includes the exact subtraction of saved endpoint values.
    rlo = rhi = Q(0)
    for k, coefficient in enumerate(lam):
        lo = dyadic(arrays['center_value_lo'][k]) - dyadic(arrays['target_upper'][k])
        hi = dyadic(arrays['center_value_hi'][k]) - dyadic(arrays['target_lower'][k])
        rlo += coefficient*(lo if coefficient >= 0 else hi)
        rhi += coefficient*(hi if coefficient >= 0 else lo)
    assert dyadic(arrays['projected_residual_lower'][0]) <= rlo
    assert dyadic(arrays['projected_residual_upper'][0]) >= rhi
    totals = {}
    for source, projection in [('center_jac', 'projected_center_jac'), ('box_hess', 'projected_box_hess')]:
        lo, hi = exact_projection(lam, arrays[source+'_lo'], arrays[source+'_hi'])
        slo, shi = arrays[projection+'_lower'].ravel(), arrays[projection+'_upper'].ravel()
        assert all(dyadic(a) <= b for a, b in zip(slo, lo))
        assert all(dyadic(a) >= b for a, b in zip(shi, hi))
        totals[source] = sum((max(abs(dyadic(a)), abs(dyadic(b))) for a, b in zip(slo, shi)), Q(0))
    R = dyadic(saved['center_projected_residual_lower'])
    A = dyadic(saved['center_projected_jacobian_l1_upper'])
    B = dyadic(saved['box_projected_hessian_entry_sum_upper'])
    assert R == dyadic(arrays['projected_residual_lower'][0]) <= rlo
    assert A >= totals['center_jac'] and B >= totals['box_hess']
    norm = sum(map(abs, lam), Q(0))
    assert dyadic(saved['lambda_l1_upper']) >= norm
    noise = dyadic(saved['observation_functional_error_upper'])
    assert noise >= ETA*dyadic(saved['lambda_l1_upper'])
    half = dyadic(saved['half_hessian_upper'])
    assert half >= B/2
    separation = dyadic(saved['whole_box_separation_lower'])
    margin = dyadic(saved['strict_exclusion_margin_lower'])
    assert separation <= R-A-half
    assert 0 < margin <= separation-noise
    return {'passed': True, 'signed_components_replayed': 343,
            'native_radius_exact': str(radius), 'eta_exact': str(ETA),
            'strict_margin_lower_exact': str(margin), 'strict_margin_lower_display': float(margin)}


def main():
    nominal = np.load(LOCAL / 'interval_optics_enclosures.npz', allow_pickle=False)
    saved_local = json.loads((LOCAL / 'passed_certificate.json').read_text())
    assert digest(LOCAL / 'interval_optics_enclosures.npz') == saved_local['input_sha256']['interval_optics_enclosures.npz']
    guard = check_global_guard(nominal)
    tangent_lower = guard.pop('tan18_lower')
    result = {'schema': 'independent-exterior-audit-v1',
              'global_guard': guard,
              'upstream_obstruction': check_upstream_obstruction(nominal, tangent_lower),
              'neighborhood': check_neighborhood(nominal),
              'new_optical_evaluations': 0, 'all_checks_pass': True,
              'complete_exterior_exclusion': False,
              'arithmetic_contract': 'Exact Fraction replay; the saved optical enclosures remain trusted after code review under their documented interval-library contract.',
              'source_sha256': digest(Path(__file__)),
              'audited_artifact_sha256': {name: digest(HERE/name) for name in (
                  'data_structural_certificate.json', 'upstream_exposure_obstruction.json',
                  'closest_rival_exclusion.json')}}
    (HERE/'audit_exterior_certificates.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
