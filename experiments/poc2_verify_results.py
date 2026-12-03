"""Add independent interval compatibility checks to a saved POC report.

Reconstructs only this harness's declared canonical fixtures and deterministic
noise. No inverse solver is rerun. Truth is used here for validation, never
for initialization. Exact-model data-floor allowances are reported separately.
"""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from risley_lattice.poc2 import canonical
from risley_lattice.poc2_verify import verify_candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs='+')
    args = parser.parse_args()
    for path in args.reports:
        report = json.loads(path.read_text())
        settings = report['settings']
        assert settings.get('generator', 'canonical_core') == 'canonical_core'
        assert settings.get('noise_model', 'sine_sqrt5_sqrt7_v1') == 'sine_sqrt5_sqrt7_v1'
        assert settings['dt'] == .05
        count, eta = settings['samples'], settings['noise']
        verified = 0
        checked = 0
        for row in report['results']:
            if row.get('fit', {}).get('theta') is None or 'truth' not in row:
                continue
            k = np.arange(count)[:, None]+1
            noise = eta*np.sin(k*np.array([np.sqrt(5), np.sqrt(7)])+np.array([.3, 1.1]))
            observations = canonical(row['truth'], count)+noise
            allowance = eta if eta > 0 else 1e-8
            fit = row['fit']
            fit['compatibility_verification'] = verify_candidate(fit['theta'], observations, allowance)
            truth_check = verify_candidate(row['truth'], observations, allowance)
            row['reference_compatibility_verification'] = truth_check
            checked += 1
            verified += fit['compatibility_verification']['verified']
            # For a rigorous two-point obstruction, explicitly account for
            # the reference generator's finite-precision interval floor.
            if eta > 0 and 'residual_upper' in truth_check:
                effective = float(np.nextafter(max(eta, truth_check['residual_upper']), np.inf))
                truth_valid = verify_candidate(row['truth'], observations, effective)
                fit_valid = verify_candidate(fit['theta'], observations, effective)
                separation = float(np.nextafter(np.max(abs(np.asarray(fit['theta'])-row['truth'])), -np.inf))
                if truth_valid['verified'] and fit_valid['verified'] and separation > .002:
                    row['two_point_obstruction'] = dict(
                        radius=.001, separation_lower=separation, allowance=effective,
                        requested_allowance=eta, both_compatible=True,
                        scope='no_single_center_covers_both_within_0.001',
                        arithmetic_assumptions=['ivx:A-fp', 'ivx:A-libm'])
            print(path.name, row['name'], 'fit_verified',
                  fit['compatibility_verification']['verified'],
                  'bound', fit['compatibility_verification'].get('residual_upper'), flush=True)
        report['interval_check_summary'] = dict(checked=checked, compatible=verified,
                                                parameter_accuracy_certified=False)
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
