"""Run the two-prism empirical POC or fit a supplied 20 Hz CSV scan.

The user authorized empirical work on 2026-09-29 after the theorem phase.
Truth is used only to create test inputs and score returned parameters.
This harness does not turn finite experiments into a recovery guarantee.
"""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from risley_lattice.poc2 import (NAMES, LO, HI, LINEAR, NONLINEAR, SPAN,
                                affine, canonical, forward, Projected,
                                FitConfig, solve14)
from risley_lattice.poc2_verify import point_enclosure, verify_candidate


def cases():
    """Predeclared development fixtures, plus a separate fixed seed set."""
    def make(name, wedges, speeds=(np.sqrt(2), -np.sqrt(3)),
             phases=(7., -11.), glass=(1.46, 1.67),
             geometry=(137., 7., 4., -6., 1.2, -2.1)):
        return name, np.array([*speeds, *wedges, *phases, *glass, *geometry])
    fixtures = [
        make('moderate', (7., -5.)),
        make('wide_signed', (-16., 14.)),
        make('edge_18', (18., -18.), glass=(1.35, 1.4),
             geometry=(112., 11., .5, -.3, -3., 2.)),
        make('same_sign', (-17., -12.), speeds=(-2.31, -.83)),
        make('reverse_order', (13., -17.), speeds=(.79, 2.63)),
        make('small_1deg', (1., -14.)),
        make('small_01deg', (.1, -14.)),
        make('small_001deg', (.01, -14.)),
        make('near_collision', (12., -15.), speeds=(1.2, 1.224)),
        make('zero_first', (0., -14.)),
        make('zero_last', (14., 0.)),
    ]
    rng = np.random.default_rng(20260929)
    for i in range(8):
        # Preserve physical order. Do not filter cases based on inverse results.
        v = LO+SPAN*rng.random(14)
        fixtures.append((f'holdout_{i+1:02d}', v))
    return fixtures


def checks():
    """Independent model parity and derivatives that matter for recovery."""
    parity = 0.
    physical_count = 0
    for name, truth in cases():
        for count in (200, 317):
            try:
                smooth = forward(truth, count)
            except ValueError:
                continue
            independent = canonical(truth, count)
            relative = np.max(abs(smooth-independent))/max(1., np.max(abs(independent)))
            parity = max(parity, relative)
            assert relative < 1e-8, (name, count, relative)
            physical_count += 1
    truth = dict(cases())['moderate']
    base, design, _, _ = affine(truth)
    derivative_errors = []
    active_sets = []
    rng = np.random.default_rng(71)
    for linear in (truth[LINEAR], [230., 19., 8., -8.]):
        target = (base+design@linear+.001*np.sin(np.arange(400))).reshape(200, 2)
        projected = Projected(truth, target, .05)
        q = truth[NONLINEAR]
        J = projected.jac(q)
        active_sets.append(projected.free.tolist())
        direction = SPAN[NONLINEAR]*rng.uniform(-.01, .01, len(NONLINEAR))
        h = 1e-6
        fd = (projected.fun(q+h*direction)-projected.fun(q-h*direction))/(2*h)
        relative = np.linalg.norm(fd-J@direction)/max(1., np.linalg.norm(J@direction))
        derivative_errors.append(float(relative))
        assert relative < 2e-5, relative
    # The closed-form plate fibers, checked independently with canonical core.
    ambiguities = {}
    for name in ('zero_first', 'zero_last'):
        v = dict(cases())[name]
        other = v.copy()
        index = 0 if name == 'zero_first' else 1
        other[index] = -2.7
        other[4+index] = 17.
        error = float(np.max(abs(canonical(v)-canonical(other))))
        assert error < 1e-10, error
        ambiguities[name] = error
    v = dict(cases())['zero_last']
    other = v.copy()
    other[8] -= 1
    other[9] += 1
    gap_fiber_error = float(np.max(abs(canonical(v)-canonical(other))))
    assert gap_fiber_error < 1e-8, gap_fiber_error
    interval_ratio = 0.
    for name in ('moderate', 'edge_18', 'small_001deg', 'zero_first'):
        v = dict(cases())[name]
        midpoint, radius, margins = point_enclosure(v)
        ratio = float(np.max(abs(forward(v)-midpoint)/radius))
        interval_ratio = max(interval_ratio, ratio)
        assert ratio < 1 and min(margins.values()) > 0, (name, ratio)
        valid = verify_candidate(v, canonical(v), 1e-8)
        assert valid['verified'], valid
        invalid_data = canonical(v)+1.
        assert not verify_candidate(v, invalid_data, 1e-8)['verified']
    assert not verify_candidate(HI, np.zeros((200, 2)), 1e-8)['verified']
    try:
        forward(HI)
    except ValueError:
        pass
    else:
        raise AssertionError('nonphysical propagation was not rejected')
    result = dict(canonical_parity_relative=parity, physical_comparisons=physical_count,
                  reduced_jacobian_errors=derivative_errors, active_sets=active_sets,
                  zero_rotor_errors=ambiguities, zero_last_gap_fiber_error=gap_fiber_error,
                  interval_parity_radius_ratio=interval_ratio)
    print(json.dumps({'checks': result}), flush=True)
    return result


def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checks-only', action='store_true')
    parser.add_argument('--cases', default='moderate,wide_signed,edge_18,same_sign,reverse_order,small_1deg,small_01deg,small_001deg,near_collision')
    parser.add_argument('--samples', type=int, default=200)
    parser.add_argument('--noise', type=float, default=0.)
    parser.add_argument('--seconds', type=float, default=45.)
    parser.add_argument('--frontend', choices=('pencil', 'fft'), default='pencil')
    parser.add_argument('--input', type=Path, help='CSV with header x,y or t,x,y at 20 Hz')
    parser.add_argument('--export-scans', action='store_true',
                        help='save generated t,x,y CSV files beside the result JSON')
    parser.add_argument('--output', type=Path, default=ROOT/'experiments/results/poc2_2026_09_29/results.json')
    args = parser.parse_args()
    if args.samples < 100 or args.noise < 0 or not np.isfinite(args.noise):
        parser.error('samples must be >=100; noise must be finite and nonnegative')
    if args.checks_only:
        checks()
        return
    config = FitConfig(max_seconds=args.seconds, frontend=args.frontend)
    records = []
    settings = dict(samples=args.samples, dt=.05, noise=args.noise,
                    completion_seconds=args.seconds, frontend=args.frontend,
                    parameter_names=NAMES, certified=False,
                    noise_model='sine_sqrt5_sqrt7_v1', generator='canonical_core')
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(dict(settings=settings, results=records),
                                          indent=2, default=native, allow_nan=False)+'\n')

    if args.input:
        table = np.genfromtxt(args.input, delimiter=',', names=True)
        if not {'x', 'y'}.issubset(table.dtype.names or ()):
            parser.error('CSV needs named x and y columns')
        if 't' in table.dtype.names and not np.allclose(np.diff(table['t']), .05,
                                                       rtol=0, atol=1e-9):
            parser.error('timestamps must be uniformly spaced by .05 seconds')
        pattern = np.column_stack((table['x'], table['y']))
        settings['samples'] = len(pattern)
        result = solve14(pattern, eta=args.noise, config=config)
        records.append(dict(name=str(args.input), fit=result))
        save()
        print(json.dumps(records[-1], default=native), flush=True)
        return
    all_cases = dict(cases())
    selected = list(all_cases) if args.cases == 'all' else args.cases.split(',')
    unknown = set(selected)-all_cases.keys()
    if unknown:
        parser.error(f'unknown cases: {sorted(unknown)}')
    for name in selected:
        truth = all_cases[name]
        record = dict(name=name, truth=truth.tolist(),
                      exact_zero_wedge=bool(np.any(truth[2:4] == 0)))
        try:
            smooth = forward(truth, args.samples)
        except ValueError:
            record['status'] = 'nonphysical_fixture'
            records.append(record)
            save()
            print(f'{name}: nonphysical fixture; retained in report, no inverse run', flush=True)
            continue
        clean = canonical(truth, args.samples)
        k = np.arange(args.samples)[:, None]+1
        # Deterministic bounded perturbation, not a statistical noise claim.
        noise = args.noise*np.sin(k*np.array([np.sqrt(5), np.sqrt(7)])+np.array([.3, 1.1]))
        record['generation_parity'] = float(np.max(abs(clean-smooth)))
        record['noise_max'] = float(np.max(abs(noise)))
        if args.export_scans:
            scan_folder = args.output.parent/'scans'
            scan_folder.mkdir(exist_ok=True)
            np.savetxt(scan_folder/f'{name}.csv',
                       np.column_stack((np.arange(args.samples)*.05, clean+noise)),
                       delimiter=',', header='t,x,y', comments='', fmt='%.17g')
        started = time.perf_counter()
        fit = solve14(clean+noise, eta=args.noise, config=config)
        record['fit'] = fit
        if fit['theta'] is not None:
            error = np.abs(np.array(fit['theta'])-truth)
            record.update(parameter_errors=error.tolist(), max_parameter_error=float(error.max()),
                          worst_parameter=NAMES[int(np.argmax(error))],
                          within_001=bool(error.max() <= .001))
            print(f'{name}: max parameter error {error.max():.3g} '
                  f'({record["worst_parameter"]}), residual {fit["max_residual"]:.3g}, '
                  f'{time.perf_counter()-started:.1f}s, {fit["status"]}', flush=True)
        else:
            print(f'{name}: {fit.get("reason", "unresolved")}', flush=True)
        records.append(record)
        save()
    recovered = sum(r.get('within_001', False) for r in records)
    fitted = sum(r.get('fit', {}).get('theta') is not None for r in records)
    print(f'Native <=0.001: {recovered}/{len(records)} listed cases; '
          f'candidates: {fitted}; results: {args.output}', flush=True)


if __name__ == '__main__':
    main()
