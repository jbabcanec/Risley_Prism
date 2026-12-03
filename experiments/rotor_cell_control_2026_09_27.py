"""Whole-cell rotor certificates on exact nonoptical coefficient controls."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.rotor_cell_exclusion import (
    propose_cell_exclusion, verify_cell_exclusion, supported_rhs_cut,
    rows_at, rectangle_outer_rows)
from risley_lattice.rotor_disk_feasibility import solve_disk


def encode(value):
    if isinstance(value, F):
        return str(value)
    raise TypeError(type(value).__name__)


def main():
    checks, evidence = [], []

    def check(name, okay):
        checks.append(dict(name=name, passed=bool(okay)))
        if not okay:
            raise AssertionError(name)

    # A common rotation is removed exactly, so these statements cover a
    # very large half-tangent interval without large derivative estimates.
    same_index = [(199, 1, 0, F(-1, 10)), (199, -1, 0, F(-1, 10))]
    answer = propose_cell_exclusion(same_index, 100, (-100, 100))
    check('opposing rows exclude every speed in entire stated cell', answer['status'] == 'excluded')
    cut = supported_rhs_cut(same_index, 100, (-100, 100), ((0, 1), (1, 1)))
    check('common rotation cancels before interval enclosure',
          cut['norm_enclosure']['component_error'] == 0 and cut['lower'] == 0)
    evidence.append(dict(name='common rotation', rows=same_index, radius2=100,
                         interval=(-100, 100), result=answer, cut=cut))
    for rows, radius, interval, expected in [
        ([(199, -1, 0, -1)], 1, (-100, 100), 'unresolved'),
        ([(0, 0, 0, -1)], 0, (-1, 1), 'excluded'),
        ([(0, 0, 0, 0)], 0, (-1, 1), 'unresolved'),
        ([(0, -1, 0, -1), (0, 0, -1, -1)], 2, (-1, 1), 'unresolved'),
        ([(0, -1, 0, -1), (0, 0, -1, -1)], F(3, 2), (-1, 1), 'excluded'),
        ([], 1, (-1, 1), 'unresolved'),
    ]:
        result = propose_cell_exclusion(rows, radius, interval)
        check('degeneracy '+repr((rows, radius)), result['status'] == expected)

    # Shared parameter p enters TWO RHS values b_i=p-2. Each separate
    # halfplane/disk only forces p>=1; the shared-rotor cut approaches p>=2.
    directions = [(20, 1, 0, 0), (21, -1, 0, 0)]
    shared_cut = supported_rhs_cut(directions, 1, (F(-1, 100), F(1, 100)),
                                   ((0, 1), (1, 1)), sqrt_bits=80)
    p_lower = 2+shared_cut['lower']/2
    check('whole-speed cut tightens shared parameter beyond 1.98', p_lower > F(99, 50))
    check('whole-speed cut retains boundary feasible p=2', p_lower <= 2)
    changed_rhs = [(k, c, s, -1000) for k, c, s, _ in directions]
    check('support cut depends on directions not current RHS bounds',
          supported_rhs_cut(changed_rhs, 1, (F(-1, 100), F(1, 100)),
                            ((0, 1), (1, 1)))['lower'] == shared_cut['lower'])
    evidence.append(dict(name='shared affine RHS contraction', rows=directions,
                         interval=(F(-1, 100), F(1, 100)), radius2=1,
                         rhs_relation='b0=b1=p-2', original_p=(1, 3),
                         contracted_p=(p_lower, 3), cut=shared_cut))

    # Two hundred rational synthetic normal rectangles, never an optical
    # screen record or forward-model evaluation.
    h, point = F(1, 5), (F(3, 20), F(1, 100))
    step = ((1-h*h)/(1+h*h), 2*h/(1+h*h))
    rectangles = []
    for k in range(200):
        rectangles.append(tuple((value-F(1, 5000), value+F(1, 5000)) for value in point))
        point = (point[0]*step[0]-point[1]*step[1], point[0]*step[1]+point[1]*step[0])
    synthetic_results = []
    for sign, interval, expected in [
        (1, (F(-201, 1000), F(-199, 1000)), 'excluded'),
        (-1, (F(-3, 5), F(3, 5)), 'excluded'),
        (1, (F(199, 1000), F(201, 1000)), 'unresolved'),
    ]:
        rows = rectangle_outer_rows(rectangles, phase_tangent_upper=F(1, 3), sign=sign)
        answer = propose_cell_exclusion(rows, F(1, 16), interval)
        check('802-row whole-cell '+repr((sign, interval)), len(rows) == 802 and answer['status'] == expected)
        synthetic_results.append(dict(sign=sign, interval=interval, **answer))
        evidence.append(dict(name='200 synthetic normal rectangles', rows=rows,
                             radius2=F(1, 16), interval=interval, result=answer))

    rng = random.Random(9272718)
    excluded, unresolved, sampled_checks = 0, 0, 0
    for case in range(100):
        rows = [(rng.randrange(7), F(rng.randrange(-3, 4), 2),
                 F(rng.randrange(-3, 4), 2), F(rng.randrange(-4, 5), 4))
                for _ in range(rng.randrange(1, 8))]
        midpoint = F(rng.randrange(-5, 6), 10)
        halfwidth = F(rng.randrange(1, 5), 1000)
        interval = (midpoint-halfwidth, midpoint+halfwidth)
        radius2 = F(rng.randrange(5), 2)
        answer = propose_cell_exclusion(rows, radius2, interval)
        if answer['status'] == 'excluded':
            excluded += 1
            for j in range(9):
                hsample = interval[0]+(interval[1]-interval[0])*F(j, 8)
                check('coefficient exclusion agrees with exact point oracle '+str((case, j)),
                      not solve_disk(rows_at(rows, hsample), radius2)['feasible'])
                sampled_checks += 1
            check('widening RHS to a compatible origin rejects old certificate '+str(case),
                  not verify_cell_exclusion([(k, c, s, max(b, F(0))) for k, c, s, b in rows],
                                            radius2, interval, answer['certificate']))
        else:
            unresolved += 1
    # Point controls supplement, rather than replace, the whole-cell proof.
    check('random coefficient cases exercise both outcomes', excluded > 0 and unresolved > 0)

    valid = dict(kind='rotor_cell_exclusion', multipliers=((0, F(1)), (1, F(1))))
    invalids = [dict(kind='feasible', multipliers=valid['multipliers']),
                dict(kind='rotor_cell_exclusion', multipliers=((0, F(-1)),)),
                dict(kind='rotor_cell_exclusion', multipliers=((0, F(0)),)),
                dict(kind='rotor_cell_exclusion', multipliers=((0, F(1)), (0, F(1)))),
                dict(kind='rotor_cell_exclusion', multipliers=((2, F(1)),)),
                dict(kind='rotor_cell_exclusion', multipliers=((True, F(1)),)),
                dict(kind='rotor_cell_exclusion', multipliers=((0, .5),)), {}]
    for i, certificate in enumerate(invalids):
        check('malformed certificate rejected '+str(i),
              not verify_cell_exclusion(same_index, 100, (-100, 100), certificate))
    forged_bounds = dict(valid, squared_norm_upper=0, midpoint_normal=(0, 0), margin=100)
    check('reported bounds ignored and original rows reconstructed',
          not verify_cell_exclusion([(0, -1, 0, -1), (0, -1, 0, -1)],
                                    1, (-1, 1), forged_bounds))
    check('negative input endpoint handled at fixed speed',
          propose_cell_exclusion(same_index, 100, (F(-1, 5), F(-1, 5)))['status'] == 'excluded')

    out = ROOT/'experiments/results/universal_attack_2026_09_27'
    out.mkdir(parents=True, exist_ok=True)
    witness = out/'rotor_cell_witnesses.json'
    witness.write_text(json.dumps(evidence, default=encode, indent=2)+'\n', encoding='utf-8')
    sources = [ROOT/'risley_lattice/rotor_cell_exclusion.py',
               ROOT/'risley_lattice/rotor_disk_feasibility.py', Path(__file__)]
    report = dict(status='PASS', controls=checks, random_coefficient_cases=100,
                  excluded_coefficient_cells=excluded, unresolved_coefficient_cells=unresolved,
                  supplementary_point_checks=sampled_checks, synthetic_normal_samples=200,
                  synthetic_results=synthetic_results, shared_affine_parameter_lower=p_lower,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  evidence_sha256=hashlib.sha256(witness.read_bytes()).hexdigest(),
                  optical_records_evaluated=0, optical_outer_rectangle_generation_implemented=False,
                  all18_reconstruction_proved=False, continuous_speed_exact_projection_claimed=False)
    (out/'rotor_cell_control.json').write_text(json.dumps(report, default=encode, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('status', 'excluded_coefficient_cells',
        'unresolved_coefficient_cells', 'synthetic_results', 'shared_affine_parameter_lower')}, default=encode))


if __name__ == '__main__':
    main()
