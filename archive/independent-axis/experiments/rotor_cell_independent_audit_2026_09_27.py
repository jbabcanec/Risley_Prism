"""Independent exact controls for rotor cell exclusion; no optical records.

This audit tests the public certificate API and exact boundary behavior.
Its finite rational probes are implementation controls, not the proof of a
continuous interval bound; the proof is reviewed in the accompanying note.
"""
import hashlib
import json
import os
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
from random import Random
import sys

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from risley_lattice.rotor_cell_exclusion import (
    propose_cell_exclusion, rectangle_outer_rows, rows_at,
    supported_rhs_cut, verify_cell_exclusion,
)

COUNTS = Counter()


def check(value, category):
    assert value, category
    COUNTS[category] += 1


def cert(weights, **metadata):
    return dict(kind='rotor_cell_exclusion', multipliers=weights, **metadata)


def direct_rows(rows, h):
    """Independent sequential complex multiplication, not binary powers."""
    q = ((1-h*h)/(1+h*h), 2*h/(1+h*h))
    out = []
    for k, x, y, b in rows:
        c, s = F(1), F(0)
        for _ in range(k):
            c, s = c*q[0]-s*q[1], c*q[1]+s*q[0]
        out.append((x*c+y*s, y*c-x*s, b))
    return tuple(out)


def feasible_at(rows, h, point, radius2):
    return (sum(x*x for x in point) <= radius2
            and all(a*point[0]+b*point[1] <= c
                    for a, b, c in direct_rows(rows, h)))


def expect_error(callback, category):
    try:
        callback()
    except (ValueError, TypeError):
        COUNTS[category] += 1
    else:
        raise AssertionError(category)


def boundary_and_corruption_checks():
    tangent = ((199, 1, 0, -F(3, 5)), (199, 0, 1, -F(4, 5)))
    weights = ((0, F(3, 5)), (1, F(4, 5)))
    interval = (-F(10), F(10))
    cut = supported_rhs_cut(tangent, 1, interval, weights)
    check(cut['lower'] == -1, 'common_rotation_tangency')
    check(cut['norm_enclosure']['squared_norm_upper'] == 1,
          'common_rotation_tangency')
    check(cut['norm_enclosure']['component_error'] == 0,
          'common_rotation_tangency')
    check(not verify_cell_exclusion(tangent, 1, interval, cert(weights)),
          'common_rotation_tangency')
    check(propose_cell_exclusion(tangent, 1, interval)['status'] == 'unresolved',
          'common_rotation_tangency')
    check(verify_cell_exclusion(tangent, F(999, 1000), interval, cert(weights)),
          'strict_disk_gap')

    cancel = ((37, F(3, 5), F(4, 5), -F(1, 10)),
              (37, -F(3, 5), -F(4, 5), -F(1, 10)))
    pair = ((0, F(1)), (1, F(1)))
    for r2 in (0, 1, F(10**20)):
        check(verify_cell_exclusion(cancel, r2, interval, cert(pair)),
              'rotating_farkas_identity')
        check(supported_rhs_cut(cancel, r2, interval, pair)['lower'] == 0,
              'rotating_farkas_identity')

    rows = ((0, 1, 0, -F(1, 100)), (1, -1, 0, -F(1, 100)))
    broad, narrow = (-F(1), F(1)), (-F(1, 10000), F(1, 10000))
    result = propose_cell_exclusion(rows, 1, broad)
    check(not result['midpoint_relaxation_feasible'] and result['status'] == 'unresolved'
          and not result['whole_cell'] and result['certificate'] is None,
          'midpoint_is_not_whole_cell')
    check(feasible_at(rows, F(1), (-F(1, 100), -F(1, 100)), 1),
          'midpoint_is_not_whole_cell')
    check(not verify_cell_exclusion(rows, 1, broad, cert(pair,
          squared_norm_upper=0, rhs_upper=-999, whole_cell=True)),
          'untrusted_metadata')
    check(verify_cell_exclusion(rows, 1, narrow, cert(pair)), 'narrow_speed_gap')
    check(propose_cell_exclusion(rows, 1, narrow)['status'] == 'excluded',
          'narrow_speed_gap')

    for wrong in ((), ((0, 0),), ((0, -1), (1, 1)), ((0, 1), (0, 1)),
                  ((-1, 1),), ((2, 1),), ((True, 1),), ((0, True),),
                  ((0, .5),), ((0, 1),), ((1, 1),)):
        check(not verify_cell_exclusion(rows, 1, narrow, cert(wrong)),
              'multiplier_corruption')
    check(not verify_cell_exclusion(rows, 1, narrow,
          dict(kind='feasible', multipliers=pair)), 'certificate_kind')
    check(not verify_cell_exclusion(rows, 1, narrow, {}), 'certificate_kind')
    for b in (0, F(1, 100), 1000):
        widened = tuple((k, c, s, b) for k, c, s, _ in rows)
        check(not verify_cell_exclusion(widened, 1, narrow, cert(pair)),
              'rhs_widening')

    # Keeping a shared affine parameter matters: b0=p-.01,b1=-p-.01.
    # Their sum is exactly -.02 for all p, whereas independent maxima over
    # p in [-1,1] give .99+.99 and lose this exclusion.
    cut = supported_rhs_cut(rows, 1, narrow, pair)
    check(-F(1, 50) < cut['lower'], 'correlated_rhs_substitution')
    upper_rows = tuple((k, c, s, F(99, 100)) for k, c, s, _ in rows)
    check(not verify_cell_exclusion(upper_rows, 1, narrow, cert(pair)),
          'correlated_rhs_substitution')
    check(cut == supported_rhs_cut(upper_rows, 1, narrow, pair),
          'cut_ignores_placeholder_rhs')
    check(cut == supported_rhs_cut(tuple((k, c, s, -1000)
          for k, c, s, _ in rows), 1, narrow, pair),
          'cut_ignores_placeholder_rhs')

    # Radius zero and a zero normal remain exact branches.
    check(verify_cell_exclusion(((0, 0, 0, -1),), 0, broad, cert(((0, 1),))),
          'zero_branches')
    check(not verify_cell_exclusion(((0, 0, 0, 0),), 0, broad, cert(((0, 1),))),
          'zero_branches')
    check(propose_cell_exclusion((), 0, broad)['status'] == 'unresolved',
          'zero_branches')

    for callback in (
        lambda: supported_rhs_cut(rows, -1, narrow, pair),
        lambda: supported_rhs_cut(rows, 1.0, narrow, pair),
        lambda: supported_rhs_cut(rows, 1, (1, -1), pair),
        lambda: supported_rhs_cut(rows, 1, (-1.0, 1), pair),
        lambda: supported_rhs_cut(((True, 1, 0, 0),), 1, narrow, ((0, 1),)),
        lambda: supported_rhs_cut(((-1, 1, 0, 0),), 1, narrow, ((0, 1),)),
        lambda: supported_rhs_cut(rows, 1, narrow, pair, sqrt_bits=0),
        lambda: supported_rhs_cut(rows, 1, narrow, pair, sqrt_bits=4097),
        lambda: supported_rhs_cut(rows, 1, narrow, pair, sqrt_bits=True),
        lambda: rectangle_outer_rows((), phase_tangent_upper=0),
        lambda: rectangle_outer_rows((), phase_tangent_upper=1, sign=True),
        lambda: rectangle_outer_rows((((1, 0), (0, 1)),), phase_tangent_upper=1),
    ):
        expect_error(callback, 'exact_input_contract')


def exact_controls():
    rng = Random(27092026)
    for case in range(48):
        rows = tuple((rng.randrange(13), F(rng.randrange(-5, 6), 7),
                      F(rng.randrange(-5, 6), 7), F(rng.randrange(-5, 6), 9))
                     for _ in range(2+case % 3))
        weights = tuple((i, F(rng.randrange(1, 5), 3)) for i in range(len(rows)))
        lo = F(rng.randrange(-20, 15), 13)
        hi = lo+F(rng.randrange(1, 8), 17)
        r2 = F(rng.randrange(0, 9), 5)
        bits = 1+case % 13
        cut = supported_rhs_cut(rows, r2, (lo, hi), weights, sqrt_bits=bits)
        bound = cut['norm_enclosure']['squared_norm_upper']
        gamma = -cut['lower']
        square_target = r2*bound
        check(gamma*gamma >= square_target, 'sqrt_outward')
        check(gamma == 0 or (gamma-F(1, 1 << bits))**2 < square_target,
              'sqrt_minimal_dyadic')
        shifted = tuple((k+300, c, s, b) for k, c, s, b in rows)
        shift_cut = supported_rhs_cut(shifted, r2, (lo, hi), weights, sqrt_bits=bits)
        check(shift_cut['lower'] == cut['lower']
              and shift_cut['norm_enclosure']['component_error']
              == cut['norm_enclosure']['component_error'], 'common_index_shift')
        reflected = tuple((k, c, -s, b) for k, c, s, b in rows)
        reflection = supported_rhs_cut(reflected, r2, (-hi, -lo), weights,
                                       sqrt_bits=bits)
        check(reflection['lower'] == cut['lower'], 'reflection_invariance')
        for j in range(7):
            h = lo+(hi-lo)*F(j, 6)
            direct = direct_rows(rows, h)
            check(direct == rows_at(rows, h), 'independent_rotation')
            gx = sum(w*direct[i][0] for i, w in weights)
            gy = sum(w*direct[i][1] for i, w in weights)
            check(gx*gx+gy*gy <= bound, 'rational_enclosure_probe')

    rectangles = (((-F(1, 3), F(2, 3)), (-F(1, 5), F(4, 5))),
                  ((-F(2, 3), F(3, 4)), (-F(1, 8), F(5, 6))))
    for sign in (-1, 1):
        rows = rectangle_outer_rows(rectangles, phase_tangent_upper=F(2, 5), sign=sign)
        check(len(rows) == 10, 'rectangle_rows')
        for h in (-F(2, 3), F(0), F(3, 5)):
            check(rows_at(rows, h) == direct_rows(rows, h), 'rectangle_rows')
        check(rows[:2] == ((0, -F(2, 5)*sign, 1, 0),
                          (0, -F(2, 5)*sign, -1, 0)), 'rectangle_sector_sign')


def main():
    boundary_and_corruption_checks()
    exact_controls()
    source = ROOT/'risley_lattice/rotor_cell_exclusion.py'
    result = dict(status='passed', exact_checks=sum(COUNTS.values()),
                  checks_by_category=dict(sorted(COUNTS.items())),
                  audited_source=str(source.relative_to(ROOT)),
                  audited_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  arithmetic='exact fractions, no floating tolerance',
                  finite_probes_are_implementation_controls_not_interval_proof=True,
                  optical_record_evaluations=0, full18_recovery_supplied=False)
    path = ROOT/'experiments/results/universal_attack_2026_09_27/rotor_cell_independent_audit.json'
    path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
