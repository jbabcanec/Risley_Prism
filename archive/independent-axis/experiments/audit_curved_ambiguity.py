"""Replay a saved two-endpoint proof with the full interval-AD evaluator."""
from lisa_failure_probe import *
from risley_lattice.fmodel import forward_iv
from risley_lattice.ivx import msub, ihi, ilo
from risley_lattice.ambiguity import certify_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    row = json.loads(args.input.read_text())
    a, b = np.array(row['a']), np.array(row['b'])
    y = vec2pat(case_at(row['case']), 1600, 80.)
    bounds, margins = [], []
    for x in (a,b):
        assert np.all(x >= LO) and np.all(x <= HI)
        fm, fr, _, _, physical = forward_iv(x, np.zeros(18), 1600, 80.)
        dm, dr = msub(fm, fr, y.ravel(), 0.)
        bounds.append(float(np.max(ihi(abs(dm), dr))))
        margins.append(physical)
    dm, dr = msub(a, 0., b, 0.)
    floors = np.maximum(0., np.nextafter(.5*np.maximum(0., ilo(abs(dm), dr)), -np.inf))
    eta = 2.54e-9
    assert max(bounds) <= eta
    assert floors[row['coordinate']] > .001
    replay = certify_pair(a, b, n_points=1600, time_limit=80.,
        pattern=y, eta=eta, tolerance=np.full(18, .001))
    assert replay['actual_accuracy_impossible']
    assert bounds == replay['observation_bounds']
    # At a smaller allowance this particular proof must decline the assertion.
    low = certify_pair(a, b, n_points=1600, time_limit=80.,
        pattern=y, eta=1e-10, tolerance=np.full(18, .001))
    assert not low['actual_accuracy_impossible']
    sources = ['experiments/curved_ambiguity_probe.py',
        'experiments/audit_curved_ambiguity.py', 'risley_lattice/ambiguity.py',
        'risley_lattice/gains.py', 'risley_lattice/separable.py',
        'risley_lattice/fmodel.py', 'risley_lattice/ivx.py', 'risley_lattice/model.py']
    result = dict(case=row['case'], input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        eta=eta, tolerance=.001, observation_bounds_full_AD=bounds,
        certified_floor=float(floors[row['coordinate']]), full_AD_margins=margins,
        lower_eta_control_declines=True, actual_accuracy_impossible=True,
        source_hashes={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
        scope='Full-AD replay shares the interval primitives; finite-noise actual-observation obstruction, not noiseless impossibility')
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
