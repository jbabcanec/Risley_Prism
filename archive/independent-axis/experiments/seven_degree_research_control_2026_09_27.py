"""Exact scalar inequalities and abstract matrices only; no optical evaluation."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.exact_native_accuracy import pi_bounds
from risley_lattice.exact_prior import ORIGINAL_GLASS_LO, ORIGINAL_GLASS_HI


def main():
    checks = []
    def check(name, value):
        assert value, name
        checks.append(name)
    check('existing exact Machin enclosure proves pi below22/7', pi_bounds(8)[1] < F(22, 7))
    check('native beam sine upper is below7/16', F(25, 180)*F(22, 7) == F(55, 126) < F(7, 16))
    check('seven-degree wedge sine upper is below1/8', F(7, 180)*F(22, 7) == F(11, 90) < F(1, 8))
    check('both native binary glass endpoints lie inside rational proof bounds',
          F(13, 10) < ORIGINAL_GLASS_LO <= ORIGINAL_GLASS_HI < F(29, 16))
    check('incoming glass root squared exceeds1', F(13, 10)**2-F(3, 4)**2 == F(451, 400) > 1)
    check('face cosine exceeds7/8 throughout declared sine cap', 1-F(1, 8)**2 > F(7, 8)**2)
    check('internal normal lower bound remains positive', F(7, 8)-F(3, 4)*F(1, 8) == F(25, 32) > 0)
    check('first tangent upper is below2/3', F(7, 16)+F(29, 128) == F(85, 128) < F(2, 3))
    check('first normalized root exceeds11/15', 1-F(2, 3)**2 > F(11, 15)**2)
    check('first outgoing sine is below7/12', F(7, 16)+(F(29, 16)-F(11, 15))/8 == F(1099, 1920) < F(7, 12))
    check('second tangent upper is below13/16', F(7, 12)+F(29, 128) == F(311, 384) < F(13, 16))
    check('second normalized root exceeds9/16', 1-F(13, 16)**2 > F(9, 16)**2)
    check('second outgoing sine is below3/4', F(7, 12)+(F(29, 16)-F(9, 16))/8 == F(71, 96) < F(3, 4))
    check('third tangent upper is125/128 below1', F(3, 4)+F(29, 128) == F(125, 128) < 1)
    margin = 1-F(125, 128)**2
    check('all normalized exit squares exceed759/16384 above1/25', margin == F(759, 16384) > F(1, 25))
    check('all outgoing vertical components exceed1/20', F(1, 5)*F(7, 8)-F(1, 8) == F(1, 20))
    t = F(11, 90)
    check('seven-degree tangent fits rational1/8 outer cap', t/(1-t*t/2) == F(1980, 16079) < F(1, 8))
    t = F(55, 126)
    S, C = t-t**3/6+t**5/120, 1-t*t/2+t**4/24-t**6/720
    check('beam Taylor endpoint lies in the alternating small chart', 0 < t < F(1, 2) and C > 0)
    check('beam tangent upper fits15/32 by exact cross multiplication',
          15*C-32*S == F(12409033028615, 192072198786048) > 0)
    check('explicit beam tangent quotient is correctly recorded', S/C == F(243611712687420, 522186793672219))
    check('rational beam tangent box implies required incoming unit-sine cap', F(225, 1249) < F(49, 256))
    check('rational wedge tangent box implies required effective face-sine cap', F(1, 65) < F(1, 64))
    check('equal-radius response-window target follows exactly',
          (F(18, 25)-F(1, 16))/(3*F(211, 200)) == F(263, 1266))
    cover_path = 'experiments/results/constructive_turbo_2026_09_22/wedge_release_bounds_affine_cover4.json'
    saved = json.loads((ROOT/cover_path).read_text())
    worst = max(saved['leaves'], key=lambda leaf: F(leaf['certificate']['squared_contraction_upper']['exact']))
    c = worst['certificate']
    r = [F(v['exact']) for v in c['relative_slope_radii']]
    rho = F(c['source_radius']['exact'])/F(c['source_midpoint']['exact'])
    q2 = F(211, 200)*sum(v*v for v in r)/(F(18, 25)-rho*rho)
    check('worst saved five-degree leaf satisfies the exact inverse inequality',
          q2 <= F(c['squared_contraction_upper']['exact']) < 1)
    q_saved = F(c['contraction_upper']['exact'])
    check('saved five-degree display bound has only small slack below1', F(994, 1000) < q_saved < F(497439, 500000))

    def matmul(A, B):
        return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(len(B)))
                           for j in range(len(B[0]))) for i in range(len(A)))
    def transpose(A): return tuple(zip(*A))
    I = tuple(tuple(F(i == j) for j in range(5)) for i in range(5))
    J = [list(row) for row in I]; J[0][1] = F(2); J[1][0] = F(-2)
    check('abstract5D map is strongly monotone with m1',
          all(J[i][j]+J[j][i] == 2*I[i][j] for i in range(5) for j in range(5)))
    gram = matmul(transpose(J), J)
    check('abstract5D Lipschitz square is5',
          gram == tuple(tuple((F(5) if i < 2 else F(1)) if i == j else F(0)
                              for j in range(5)) for i in range(5)))
    old = tuple(tuple(I[i][j]-J[i][j] for j in range(5)) for i in range(5))
    check('unit-step near-identity criterion fails the abstract map', matmul(transpose(old), old)[0][0] == 4)
    step = tuple(tuple(I[i][j]-J[i][j]/5 for j in range(5)) for i in range(5))
    gram_step = matmul(transpose(step), step)
    check('relaxed strongly monotone step has squared norm at most4/5',
          all(gram_step[i][j] == (F(4, 5) if i < 2 else F(16, 25)) if i == j
              else gram_step[i][j] == 0 for i in range(5) for j in range(5)))
    check('positive diagonal alone does not establish joint monotonicity', F(1)-2*F(2)+F(1) == -2)
    paths = (cover_path, 'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'experiments/seven_degree_research_control_2026_09_27.py',
        'paper/EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md',
        'paper/EXACT_MONOTONE_WEDGE_2026_09_22.md',
        'paper/FIFTEEN_DEGREE_SCOPE_2026_09_23.md',
        'tmp/pdfs/seven_degree_2026_09_27/sources.json')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        normalized_exit_root_square_lower=str(margin), normalized_exit_root_lower='1/5',
        outgoing_unit_vertical_lower='1/20', strict_bounds=True,
        rational_wedge_tangent_box='[-1/8,1/8]', rational_beam_tangent_box='[-15/32,15/32]',
        saved_five_degree_q_upper=str(q_saved), saved_worst_leaf_path=worst['path'],
        seven_degree_inverse_proved=False, full18_recovery_proved=False,
        optical_states=0, optical_records=0, optical_numerical_evaluations=0,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    out = ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_research_control.json'
    out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'scalar/research checks; saved5deg q', float(q_saved))


if __name__ == '__main__': main()
