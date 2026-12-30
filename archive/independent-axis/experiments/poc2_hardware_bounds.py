"""Prove a uniform two-prism hardware/noise regime and run its bounded inverse.

This verifies an entire declared tolerance box with interval AD. Hardware
outside the box is not excluded. --checks exercises the implementation;
its few test observations are not the source of the uniform guarantee.
"""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from risley_lattice.poc2 import NAMES, affine
from risley_lattice.poc2_verify import point_enclosure, verify_candidate
from risley_lattice.poc2_bounds import (prepare, uniform_certificate, guaranteed_solve,
                                      _fast_update, _precise_update)


def declared_profile(name):
    center = np.array([1.4, -1.7, 16., -14., 7., -11., 1.46, 1.67,
                       137., 7., 4., -6., 1.2, -2.1])
    radii = np.array([.000025, .000025, .0125, .0125, .0125, .0125,
                      .00075, .00075, .25, .075, .0075, .0075, .0075, .0075])
    if name == 'edge':
        center[2:4] = 17.96875, -17.96875
        center[6:8] = 1.35, 1.4
        center[8:] = 112., 11., .5, -.3, -3., 2.
        radii[2:4] = .03125
    elif name != 'wide':
        raise ValueError('unknown profile')
    return center, radii


def checks(core, certificate):
    center, radii = certificate['center'], certificate['radii']
    count = core['count']
    J = core['point']['J']
    vv = np.broadcast_to(center, (14, 14)).astype(complex).copy()
    vv[np.arange(14), np.arange(14)] += 1e-25j
    base, design, _, _ = affine(vv, count, safe_trials=False)
    nonlinear_jac = (base+np.einsum('kmi,ki->km', design, vv[:, [8, 9, 12, 13]])).imag.T/1e-25
    derivative_error = float(np.max(abs(J-nonlinear_jac)))
    assert np.all(abs(J-nonlinear_jac) <= core['point']['Jr']+1e-10), derivative_error
    directions = [np.zeros(14), np.full(14, .8),
                  .8*np.where(np.arange(14) % 2, 1., -1.)]
    observations = []
    eta = certificate['eta_max']
    weakest = int(np.argmax(certificate['noise_gain']))
    for direction in directions:
        truth = center+radii*direction
        fm, fr, _ = point_enclosure(truth, count)
        amplitude = .9*max(0., eta-float(np.max(fr)))
        for mode in ('alternating', 'aligned_with_inverse'):
            sign = (np.where(np.arange(2*count) % 2, 1., -1.) if mode == 'alternating'
                    else np.sign(core['C'][weakest]))
            y = fm+amplitude*sign.reshape(count, 2)
            assert verify_candidate(truth, y, eta)['verified']
            estimate = guaranteed_solve(y, core, certificate, eta)
            errors = abs(estimate['theta']-truth)
            assert np.all(errors <= estimate['error_bounds'])
            assert np.all(estimate['error_bounds'] <= certificate['tolerance'])
            observations.append(dict(direction=direction, mode=mode,
                                     observed_errors=errors, result=estimate))
    y = point_enclosure(center, count)[0].ravel()
    fast, fast_radius = _fast_update(center, y, core, certificate)
    precise, precise_radius = _precise_update(center, y, core, certificate, 40)
    assert np.all(abs(fast-precise) <= fast_radius+precise_radius)
    assert np.all(precise_radius <= certificate['round_budget'])
    try:
        guaranteed_solve(y.reshape(count, 2), core, certificate, eta*1.01)
    except ValueError:
        pass
    else:
        raise AssertionError('above-threshold allowance was not refused')
    wrong_core = dict(core, C=core['C']+1e-4)
    try:
        guaranteed_solve(y.reshape(count, 2), wrong_core, certificate, eta)
    except ValueError:
        pass
    else:
        raise AssertionError('mismatched certificate was not refused')
    return dict(passed=True, derivative_discrepancy=derivative_error,
                precision_fallback_radius=precise_radius, observations=observations,
                scope='implementation controls; the interval box inequality proves uniformity')


def serialize(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('wide', 'edge'), default='wide')
    parser.add_argument('--hardware', type=Path, help='JSON with center and radii arrays in NAMES order')
    parser.add_argument('--samples', type=int, default=200)
    parser.add_argument('--epsilon', type=float, default=.001)
    parser.add_argument('--preconditioner', choices=('pinv', 'minimax'), default='pinv')
    parser.add_argument('--checks', action='store_true')
    parser.add_argument('--input', type=Path, help='observed x,y or t,x,y CSV at 20 Hz')
    parser.add_argument('--noise', type=float, help='hard allowance for the supplied observations')
    parser.add_argument('--output', type=Path,
                        default=ROOT/'experiments/results/poc2_2026_09_29/uniform_hardware.json')
    args = parser.parse_args()
    if args.hardware:
        specification = json.loads(args.hardware.read_text())
        center, radii = np.array(specification['center']), np.array(specification['radii'])
    else:
        center, radii = declared_profile(args.profile)
    core = prepare(center, args.samples, args.preconditioner)
    certificate = uniform_certificate(core, radii, args.epsilon)
    report = dict(parameter_names=NAMES, declared_center=center, declared_radii=radii,
                  certificate=certificate,
                  scope_warning='requires independent justification of this hardware box; not full-native-prior exclusion')
    print('certified:', certificate['certified'], 'beta:', certificate.get('beta'),
          'eta_max:', certificate.get('eta_max'),
          'iterations:', certificate.get('iteration_bound'), flush=True)
    if certificate['certified'] and args.checks:
        report['implementation_checks'] = checks(core, certificate)
        print('implementation controls passed', flush=True)
    if args.input:
        if args.noise is None:
            parser.error('--input requires --noise')
        table = np.genfromtxt(args.input, delimiter=',', names=True)
        if not {'x', 'y'}.issubset(table.dtype.names or ()):
            parser.error('input CSV requires x and y columns')
        if 't' in table.dtype.names and not np.allclose(
                table['t'], np.arange(table.size)/20, rtol=0, atol=1e-9):
            parser.error('timestamps must represent k/20 starting at zero; phases refer to that origin')
        y = np.column_stack((table['x'], table['y']))
        report['recovery'] = guaranteed_solve(y, core, certificate, args.noise)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, default=serialize, indent=2, allow_nan=False)+'\n')
    print(args.output, flush=True)


if __name__ == '__main__':
    main()
