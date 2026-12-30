"""Replay interval claims in sections 5 and 7.5 of the Risley paper.

Run with python -B from the Wedge repository root. Supply --data if the
publication data directory is elsewhere. This script does not rerun the
optimizer. The recorded decimal settings are re-encoded into rational charts.
The 20 Hz checker uses half-angle rotations. The 800 Hz path uses direct
trigonometric intervals at k/800 seconds and the archived decimal inputs.
"""
import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path.cwd()
ARCHIVE = ROOT / 'research/full18/blind_full_prior_2026_12_01'
sys.path[:0] = [str(ROOT), str(ARCHIVE)]
import realistic as r
import numpy as np
from research.full18.realizability_2026_12_22.engine.bounds import Rays, arithmetic


def require(test, detail):
    if not test:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def fit_vector(t):
    return np.r_[t['speeds_turns_per_s'], np.tan(np.deg2rad(t['wedge_angles_deg'])),
                 np.deg2rad(t['thick_side_at_start_deg']), t['glass'], t['screen_mm'],
                 t['gap_mm'], np.tan(np.deg2rad(t['tilt_deg'])), t['offset_mm']]


def uniform_bound(x, obs):
    chart = {k: Q(s) for k, s in r.finder.plain_chart(x).items()}
    require(r.inside(chart), '20 Hz chart outside the archived bounds')
    trace = r.timed_trace.trace_rays(r.TIMES_EXACT, chart, 96)
    require(trace is not None, '20 Hz physical test')
    rays, _ = trace
    error = max(max(abs(Q(v.lower) * 1000 - int(u)), abs(Q(v.upper) * 1000 - int(u)))
                for pair, vals in zip(obs, rays, strict=True)
                for v, u in zip(vals, pair, strict=True))
    require(error <= 10, '20 Hz allowance')
    return float(error), rays, chart


def direct_bound(x, obs, rescale):
    x = np.array(x, dtype=float)
    if rescale:
        x[:3] *= 40
        x[6:9] /= 2 * np.pi
    box = [(Q(str(float(z))),) * 2 for z in x]
    ctx = arithmetic(96)
    rays = Rays(box, 'december', ctx)
    largest = 0
    require(len(obs) == 200, 'expected 200 exposures')
    for i, b in enumerate(obs):
        tm = Q(i, 800)
        out = rays.trace(rays.orientations(tm, tm), strict=True)
        for v, u in zip(out, b, strict=True):
            largest = max(largest, abs(v.l * 1000 - int(u) * ctx.S),
                          abs(v.h * 1000 - int(u) * ctx.S))
    require(largest <= 10 * ctx.S, '800 Hz allowance')
    return largest / ctx.S


def pair191(x, obs, fitted):
    error_a, rays_a, chart_a = uniform_bound(x, obs)
    error_b, rays_b, chart_b = fitted
    delta = max(max(abs(Q(u.lower) - Q(v.upper)), abs(Q(u.upper) - Q(v.lower))) * 1000
                for a, b in zip(rays_a, rays_b, strict=True)
                for u, v in zip(a, b, strict=True))
    half = abs(chart_a['d'] - chart_b['d']) / 2
    require(error_a < 5.480 and error_b < 6.690 and delta < Q('3.032'), 'record 191 residual')
    require(half > Q('16.2419'), 'record 191 minimax bound')
    print('Record 191, generator/fit/pair (um), half screen difference (mm)',
          error_a, error_b, float(delta), float(half), flush=True)


def main(data):
    # The generator defaults changed after these specific two runs.
    r.GLASS = (1.45, 1.55)
    r.INDEX = (Q(29, 20), Q(31, 20))
    r.use_realistic_ranges()
    saved = load(data / '800Hz/exact800.json')
    bound_g, bound_f = [], []
    for name, count, solved in [('realistic_results_20261210.json', 200, 199),
                                ('realistic_known_glass_results_20261211.json', 100, 100)]:
        path = ARCHIVE / name
        raw = load(path)
        blind = count == 200
        if blind:
            require(sha256(path.read_bytes()).hexdigest() == saved['archive_sha256'],
                    'blind archive digest, check line endings')
        require(len(raw['rows']) == count, name)
        verified = []
        for i, nat, x, data_mm, dead in r.scans(raw['seed'], count):
            row = raw['rows'][i]
            require(np.array_equal(nat, row['truth']), (name, i, 'seed mismatch'))
            obs = np.rint(data_mm * 1000)
            if blind:
                old = saved['rows'][i]
                value = direct_bound(x, obs, True)
                bound_g.append(value)
                require(abs(old['gen_bound_um'] - value) < 2e-8, ('high-speed generator', i))
            if row['solved']:
                y = fit_vector(row['found'])
                result = uniform_bound(y, obs)
                require(abs(result[0] - row['max_error_um']) < 2e-8, ('20 Hz', name, i))
                verified.append(result[0])
                if blind:
                    value = direct_bound(y, obs, True)
                    bound_f.append(value)
                    require(abs(old['fit_bound_um'] - value) < 2e-8, ('high-speed fit', i))
                    if i == 191:
                        pair191(x, obs, result)
        require(len(verified) == solved and dead == raw['no_light'], (name, 'inventory'))
        print(name, 'accepted', len(verified), 'median, P90, max (um)',
              np.percentile(verified, [50, 90, 100]), flush=True)
    require(max(bound_g) < 5.5 and max(bound_f) < 6.690, 'rescaled maxima')
    print('800 Hz maxima (um)', max(bound_g), max(bound_f), flush=True)
    new = load(data / '800Hz/new120.json')
    bounds = [direct_bound(new[key], new['observations_um'], False) for key in ['truth', 'fit']]
    require(bounds[0] < 5.5 and bounds[1] < 5.342, 'new record')
    print('Independent 120 Hz record, generator/fit (um)', *bounds, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'paper_optics/working/data')
    main(parser.parse_args().data)

