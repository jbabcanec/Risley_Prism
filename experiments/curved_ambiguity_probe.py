"""Fit finite ambiguity witnesses along the curved glass/wedge valley.

Truth generates a synthetic observation and proposes the endpoints. This is an
oracle-assisted impossibility audit, never a blind inverse solver. Fix a glass
index on each side of its true value, fit the other coordinates, then validate
both finite endpoints on the entire original sample grid using interval physics.
"""
from lisa_failure_probe import *
from scipy.optimize import least_squares
from risley_lattice.ambiguity import certify_pair
from risley_lattice.gains import GainResidual
from risley_lattice.separable import NONLINEAR


def endpoint(truth, y, coordinate, displacement, budget):
    initial = truth.copy()
    initial[coordinate] += displacement
    j = coordinate - 9
    initial[3+j] = np.rad2deg(np.arctan(
        (truth[coordinate]-1)*np.tan(np.deg2rad(truth[3+j])) /
        (initial[coordinate]-1)))
    residual = GainResidual(initial, y, np.ones(len(y), bool))
    fixed = int(np.flatnonzero(NONLINEAR == coordinate)[0])
    free = np.arange(len(NONLINEAR)) != fixed

    def expand(q):
        full = residual.q0.copy()
        full[free] = q
        return full

    fit = least_squares(
        lambda q: residual.fun(expand(q)), residual.q0[free],
        jac=lambda q: residual.jac(expand(q))[:, free],
        bounds=(residual.lo[free], residual.hi[free]),
        x_scale=residual.scale[free], ftol=1e-14, xtol=1e-14,
        gtol=None, max_nfev=budget)
    residual.fun(expand(fit.x))
    x = residual.base.v.copy()
    assert x[coordinate] == initial[coordinate]
    return x, dict(nfev=fit.nfev,
        canonical_sup=float(np.max(abs(vec2pat(x, len(y), len(y)*DT)-y))),
        smooth_sup=float(np.max(abs(fit.fun))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=int, default=723421)
    parser.add_argument('--coordinate', type=int, choices=[9,10,11], default=9)
    parser.add_argument('--displacement', type=float, default=.0011)
    parser.add_argument('--eta', type=float, default=4.874459105072007e-9)
    parser.add_argument('--budget', type=int, default=300)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    truth = case_at(args.case)
    y = vec2pat(truth, 1600, 80.)
    start = time.perf_counter()
    a, ia = endpoint(truth, y, args.coordinate, -args.displacement, args.budget)
    b, ib = endpoint(truth, y, args.coordinate, args.displacement, args.budget)
    certificate = certify_pair(a, b, n_points=1600, time_limit=80.,
        pattern=y, eta=args.eta, tolerance=np.full(18, .001))
    record = dict(case=args.case, coordinate=args.coordinate, a=a, b=b,
        endpoint_fits=[ia,ib], certificate=certificate,
        seconds=time.perf_counter()-start,
        scope='Truth-assisted witness generation; final interval endpoint proof, full 80 seconds, no masking')
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(record, stream, indent=2,
            default=lambda v: v.tolist() if isinstance(v, np.ndarray) else float(v))
    print(json.dumps(dict(case=args.case, endpoint_fits=[ia,ib],
        actual_eta=certificate.get('actual_observation_eta'),
        actual_impossible=certificate.get('actual_accuracy_impossible'),
        seconds=record['seconds'])), flush=True)


if __name__ == '__main__':
    main()
