"""Exact free-polytope controls. No optical states, records or observations."""
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path
import copy
import hashlib
import json
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.finite_lag_response_cones_2026_09_27 import (
    response_cone_enclosure, shared_rotor_enclosure,
    verify_response_cone, verify_shared_rotor)


def solve_square(a, rhs):
    m = [[F(x) for x in row] + [F(y)] for row, y in zip(a, rhs)]
    for j in range(len(m)):
        p = next((i for i in range(j, len(m)) if m[i][j]), None)
        if p is None:
            return None
        m[j], m[p] = m[p], m[j]
        divisor = m[j][j]
        m[j] = [x / divisor for x in m[j]]
        for i in range(len(m)):
            if i != j:
                factor = m[i][j]
                m[i] = [x - factor * y for x, y in zip(m[i], m[j])]
    return tuple(row[-1] for row in m)


def independent_vertices(ratios, factor, direct):
    # Variables (H,b1,b2,b3). Enumerate active hyperplanes, without using
    # the implementation's crossover list or piecewise support formula.
    rows, rhs = [], []
    for sign, bound in ((-1, -factor[0]), (1, factor[1])):
        rows.append((sign, 0, 0, 0)); rhs.append(bound)
    for j, ((lo, hi), (lower, upper)) in enumerate(zip(ratios, direct), 1):
        for hco, bco, bound in ((lo, -1, 0), (-hi, 1, 0),
                                 (0, -1, -lower), (0, 1, upper)):
            row = [F(0)] * 4; row[0] = hco; row[j] = bco
            rows.append(tuple(row)); rhs.append(bound)
    vertices = set()
    for active in combinations(range(len(rows)), 4):
        x = solve_square([rows[i] for i in active], [rhs[i] for i in active])
        if x is not None and all(sum(a*b for a,b in zip(row,x)) <= y
                                 for row,y in zip(rows,rhs)):
            vertices.add(x)
    return vertices


def independent_range(vertices, delta, distance):
    values = [d * sum(b*x for b,x in zip(vertex[1:], inc))
              for vertex, inc, d in product(vertices, product(*delta), distance)]
    return (min(values), max(values)) if values else None


def main():
    checks = []
    def check(name, condition):
        assert condition, name
        checks.append(name)
    z = (F(0), F(0)); one = (F(1), F(1))
    ratios = (one,) * 3
    args = (((F(2),F(2)),(-F(1),-F(1)),z), ratios, (F(1),F(10)), one)
    p = response_cone_enclosure(*args)
    check('shared scale improves independent signed columns',
          p['enclosure'] == (F(1),F(10)) and F(2)*1-10 == -8)
    check('fresh caller replay', verify_response_cone(*args,p))
    check('hypotheses not optical-source verified', p['source_binding_verified'] is False)

    # Interior support minimum, impossible to find using factor endpoints only.
    interior = response_cone_enclosure((one,(-F(1),-F(1)),z),
        (one,(F(0),F(2)),z),(F(1),F(4)),one,
        direct_bounds=((F(0),F(10)),(F(0),F(3)),z))
    check('strict interior crossover minimum', interior['enclosure'][0] == -F(3,2)
          and interior['lower_witness']['factor'] == F(3,2))
    check('at most eight support candidates', len(interior['candidates']) <= 8)

    # Independent exact vertex comparison on different deterministic free boxes.
    rng = random.Random(92711)
    comparisons = 0
    for i in range(24):
        ratio = tuple((F(rng.randrange(0,4),3),F(rng.randrange(4,10),3)) for _ in range(3))
        factor = (F(1,2),F(rng.randrange(2,6)))
        direct = tuple((F(rng.randrange(0,4),4),F(rng.randrange(5,16),2)) for _ in range(3))
        delta = tuple(tuple(sorted((F(rng.randrange(-6,7),4),F(rng.randrange(-6,7),4)))) for _ in range(3))
        distance = (F(2,3),F(7,3))
        vertices = independent_vertices(ratio,factor,direct)
        result = response_cone_enclosure(delta,ratio,factor,distance,direct_bounds=direct)
        check('independent four-dimensional vertex optimum '+str(i),
              result['enclosure'] == independent_range(vertices,delta,distance))
        if vertices:
            comparisons += 1
            for side in ('lower_witness','upper_witness'):
                w=result[side]; h=w['factor']; b=w['columns']
                check('attained abstract support '+str(i)+side,
                      all(l*h <= x <= u*h and dl <= x <= du
                          for x,(l,u),(dl,du) in zip(b,ratio,direct))
                      and w['value'] == w['distance']*sum(x*y for x,y in zip(b,w['increments'])))

    common_args = (((F(2),F(2)),(-F(1),-F(1)),z),
                   (F(1,4),F(1,2)),(z,z,z),ratios,one,one)
    common = shared_rotor_enclosure(*common_args)
    independent = response_cone_enclosure(((F(1,2),F(1)),(-F(1,2),-F(1,4)),z),ratios,one,one)
    check('synchronized mixed signs preserve common rotor factor',
          common['enclosure'] == (F(1,4),F(1,2)) and independent['enclosure'][0] == 0)
    check('shared-factor caller replay',verify_shared_rotor(*common_args,common))
    compensated = shared_rotor_enclosure((one,(-F(1),-F(1)),z),(-F(2),F(2)),
                                         (z,z,z),ratios,(F(1),F(10)),(F(2),F(4)))
    check('exact compensated abstract branch retained',compensated['enclosure']==z)
    returned = shared_rotor_enclosure(((-F(2),F(3)),)*3,z,(z,z,z),ratios,(F(1),F(10)),one)
    check('exact simultaneous return retained',returned['enclosure']==z)
    mismatch = shared_rotor_enclosure(*common_args[:2],
        ((-F(1,100),F(1,100)),)*3,*common_args[3:])
    check('near synchrony has finite outward mismatch',mismatch['enclosure']==(F(11,50),F(53,100)))

    # Separate shared-c endpoint theorem, checked by full free-vertex enumeration.
    factor=(F(1),F(3)); ratio=((F(1,2),F(2)),)*3
    direct=((F(1),F(4)),(F(0),F(3)),(F(1,3),F(5)))
    amplitude=((-F(2),-F(1)),(F(1),F(3)),(-F(1),F(1)))
    common_c=(-F(3,2),F(1,3)); errors=((-F(1,7),F(1,5)),)*3
    vertices=independent_vertices(ratio,factor,direct)
    vals=[d*sum(b*(a*c+e) for b,a,e in zip(v[1:],aa,ee))
          for v,aa,ee,c,d in product(vertices,product(*amplitude),product(*errors),common_c,(F(1),F(2)))]
    shared=shared_rotor_enclosure(amplitude,common_c,errors,ratio,factor,(F(1),F(2)),direct_bounds=direct)
    check('independent common-factor free-polytope vertices',shared['enclosure']==(min(vals),max(vals)))

    impossible=response_cone_enclosure((one,)*3,(z,)*3,one,one,direct_bounds=(one,)*3)
    check('inconsistent generic hypotheses not a feasibility claim',
          impossible['status']=='inconsistent_hypotheses' and impossible['enclosure'] is None)
    zeros=response_cone_enclosure(((-F(10),F(10)),)*3,(z,)*3,one,one)
    check('rank-zero response columns retained',zeros['enclosure']==z)
    for name,path,value in [('result',('enclosure',),z),('source flag',('source_binding_verified',),True),
                           ('boolean integer alias',('context','factor_bounds'),(True,F(10)))]:
        bad=copy.deepcopy(p);target=bad
        for key in path[:-1]:target=target[key]
        target[path[-1]]=value
        check('reject corrupted '+name,not verify_response_cone(*args,bad))
    check('reject changed caller increment',not verify_response_cone((one,one,z),*args[1:],p))
    check('reject changed shared factor',not verify_shared_rotor(common_args[0],(F(1,4),F(2)),*common_args[2:],common))
    for label,bad_ratio,bad_factor in [('float',((0.0,1),)*3,one),
                                     ('bool',((False,1),)*3,one),
                                     ('negative',((-1,1),)*3,one),
                                     ('zero factor',ratios,(0,1))]:
        try:response_cone_enclosure((one,)*3,bad_ratio,bad_factor,one)
        except ValueError:check('reject invalid '+label,True)
        else:check('reject invalid '+label,False)

    files=['risley_lattice/finite_lag_response_cones_2026_09_27.py',
           'paper/FINITE_LAG_RESPONSE_CONES_2026_09_27.md',
           'experiments/finite_lag_response_cones_2026_09_27.py']
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_polytope_comparisons=comparisons,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0)
    path=ROOT/'experiments/results/universal_attack_2026_09_27/finite_lag_response_cones.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:report[k] for k in ('status','check_count','independent_polytope_comparisons')}))


if __name__=='__main__':main()
