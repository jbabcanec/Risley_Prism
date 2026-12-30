"""Exact rational finite-scan certificates, with nonoptical matrix controls.

No optical model, observations, recovery campaign, or statistical bound is
used. Numerical SVDs below only corroborate the exact rational proofs.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from risley_lattice import constructive_rotor_tolerances as ct


def fourier(n):
    tau = np.arange(200)/20-199/40
    return np.exp(2j*np.pi*tau[:, None]*(np.asarray(ct.LABELS)@n))/np.sqrt(200)


def chebyshev(n, phase):
    gamma = 2*np.pi*np.arange(200)[:, None]/20*n+phase
    return np.stack([np.prod(np.cos(gamma*np.array(a)), axis=1)
                     *2**(sum(x > 0 for x in a)/2)
                     for a in ct.MONOMIALS], axis=1)/np.sqrt(200)


def main():
    structure = ct.structural_certificate()
    condition = ct.conditioning_certificate(F(1, 2000))
    gram = ct.frequency_gram_certificate()
    nearby = ct.frequency_neighborhood_certificate()
    assert gram["lower_bound"] == F(83, 125)
    assert nearby["projected_gram_min_lower"] > F(2, 5)
    assert condition["condition_upper"] < F(1707, 1000)
    assert ct.conditioning_certificate(F(1, 1566))["condition_upper"] == 2

    expected = {(0, 0, 0): 25, (1, 0, 0): 28, (2, 0, 0): 168,
                (1, 1, 0): 84, (3, 0, 0): 32, (2, 1, 0): 16,
                (1, 1, 1): 8}
    norms = ct.monomial_row_squared_norms()
    assert all(norms[q] == value for q, value in expected.items())

    n0 = np.array(list(map(float, ct.WITNESS_SPEEDS)))
    phase = np.array([.11, -.23, .31])
    v0 = fourier(n0)
    assert np.max(np.abs(v0.conj().T@v0-np.eye(129))) < 8e-14
    e0 = chebyshev(n0, phase)
    assert np.max(np.abs(e0.T@e0-np.eye(35))) < 8e-14
    corner_singulars = []
    near_gram_eigenvalues = []
    tau = np.arange(200)/20-199/40
    for sign in product((-1, 1), repeat=3):
        n = n0+np.array(sign)/2000
        sv = np.linalg.svd(fourier(n), compute_uv=False)
        se = np.linalg.svd(chebyshev(n, phase), compute_uv=False)
        for values in (sv, se):
            assert values[-1] > float(condition["singular_min_lower"])
            assert values[0] < float(condition["singular_max_upper"])
        corner_singulars.append(dict(sign=sign, fourier=(float(sv[-1]), float(sv[0])),
                                     polynomial=(float(se[-1]), float(se[0]))))
        nsmall = n0+np.array(sign)/100000
        v = fourier(nsmall)
        q = np.linalg.qr(v, mode="reduced")[0]
        deriv = (2j*np.pi*tau[:, None]
                 *np.exp(2j*np.pi*tau[:, None]*nsmall)/np.sqrt(200))
        w = deriv-q@(q.conj().T@deriv)
        smallest = float(np.linalg.eigvalsh(w.conj().T@w)[0])
        assert smallest > float(nearby["projected_gram_min_lower"])
        near_gram_eigenvalues.append(smallest)

    # Independent numerical DFT-complement sum checks the sign/scaling.
    missing = np.array(gram["missing_dft_bins"])
    delta = np.array(ct.WITNESS_BINS)[None, :]-missing[:, None]
    d = -2j*np.pi*.05/(1-np.exp(2j*np.pi*delta/200))
    gn = d.conj().T@d
    gc = np.array([[complex(float((x[0][0]+x[0][1])/2),
                            float((x[1][0]+x[1][1])/2)) for x in row]
                   for row in gram["gram_intervals"]])
    assert np.max(np.abs(gn-gc)) < 2e-11
    numerical_eigenvalues = np.linalg.eigvalsh(gn)
    assert numerical_eigenvalues[0] > float(gram["lower_bound"])

    # A bounded polynomial/noise example verifies the error-bound interface.
    rational_d = [F((i % 9)-4, 50) for i in range(35)]
    rational_d[0] = F(7)
    assert sum(x*x for x in rational_d[1:]) < 1
    dc = np.array(list(map(float, rational_d)))
    speed_error = F(1, 100000)
    phase_error = F(1, 100000)
    nhat = n0+np.array([1, -1, 1])*float(speed_error)
    phat = phase+np.array([-1, 1, -1])*float(phase_error)
    eta, rho = F(1, 1000000), F(1, 2000000)
    noise = float(eta)*np.cos(np.arange(200)*1.37)
    tail = float(rho)*np.sin(np.arange(200)*.913)
    y = np.sqrt(200)*e0@dc+noise+tail
    dhat = np.linalg.lstsq(np.sqrt(200)*chebyshev(nhat, phat), y, rcond=None)[0]
    projection = ct.projection_error_certificate(
        noise_bound=eta, tail_bound=rho,
        estimated_speed_radius_hz=speed_error, rotor_speed_error_hz=speed_error,
        midpoint_phase_error_rad=ct.midpoint_phase_error_bound(
            origin_phase_error_rad=phase_error, speed_error_hz=speed_error),
        nonconstant_coefficient_norm_bound=1)
    assert np.linalg.norm(dhat-dc) < float(
        projection["normalized_chebyshev_error_l2_upper"])
    # A data-derived energy bound is valid as well; inflate the computed RMS
    # before converting to a rational input (this is only a numerical control).
    rms = F(str(np.linalg.norm(y-y.mean())/np.sqrt(200)+1e-12))
    energy = ct.coefficient_energy_bound(demeaned_record_rms_upper=rms,
                                         noise_bound=eta, tail_bound=rho)
    assert float(energy) > np.linalg.norm(dc[1:])

    refusals = []
    for label, call in (
        ("uncertified_rank", lambda: ct.conditioning_certificate(F(1, 522))),
        ("too_large_gram_lower_bound", lambda: ct.frequency_gram_certificate(F(7, 10))),
        ("missing_coefficient_norm", lambda: ct.projection_error_certificate(
            noise_bound=eta, rotor_speed_error_hz=speed_error)),
        ("uncertified_frequency_neighborhood", lambda:
            ct.frequency_neighborhood_certificate(F(1, 1000))),
        ("negative_noise", lambda: ct.projection_error_certificate(noise_bound=-1)),
    ):
        try:
            call()
        except ValueError:
            refusals.append(label)
        else:
            raise AssertionError("Missing refusal: "+label)

    report = dict(scope="Exact ideal-grid matrix bounds; no optical recovery or seed-basin certificate",
                  structure=structure, conditioning=condition,
                  frequency_gram=gram, frequency_neighborhood=nearby,
                  monomial_row_squared_norms=norms,
                  projection_example=projection,
                  numerical_corroboration=dict(
                      corners=corner_singulars,
                      near_frequency_gram_minima=near_gram_eigenvalues,
                      witness_frequency_gram_eigenvalues=numerical_eigenvalues.tolist(),
                      projection_actual_error=float(np.linalg.norm(dhat-dc))),
                  negative_controls=refusals, all_passed=True)
    destination = ROOT/"experiments/results/constructive_rotors_2026_09_22/tolerances.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(ct.serializable(report), indent=2), encoding="utf-8")
    print(json.dumps(dict(all_passed=True,
                          condition_upper=float(condition["condition_upper"]),
                          witness_gram_lower=float(gram["lower_bound"]),
                          neighborhood_gram_lower=float(nearby["projected_gram_min_lower"]),
                          numerical_gram_min=float(numerical_eigenvalues[0]),
                          projection_bound=float(projection["normalized_chebyshev_error_l2_upper"]),
                          projection_actual_error=float(np.linalg.norm(dhat-dc)),
                          output=str(destination)), indent=2))


if __name__ == "__main__":
    main()
