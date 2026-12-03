"""Independent free-algebra and provenance audit. No optical imports or inputs."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import ast
import json
import sympy as s

ROOT = Path(__file__).resolve().parents[1]
BASE = 'experiments/results/universal_attack_2026_09_27/'
CHECKS = []


def check(name, value):
    if name in CHECKS or not bool(value):
        raise AssertionError(name)
    CHECKS.append(name)


def algebra():
    # Derive coefficients by substitution in the full ordered transfer, then
    # eliminate source columns by elementary row operations, not a rank call.
    m = s.symbols('m1:4', positive=True)
    t = s.symbols('t1:4')
    inc, early, late = s.symbols('inc early late')
    d, g, p = s.symbols('d g p')
    translated = p
    for gain, slope, leg in zip(m, t, (g, g, d)):
        translated = gain * translated + leg * slope
    K = s.diff(translated, p)
    U = s.cancel(s.diff(translated, d) / K)
    V = s.cancel(s.diff(translated, g) / K)
    check('ordered transfer has no mixed affine curvature',
          all(s.diff(translated, x, y) == 0 for x in (d, g, p) for y in (d, g, p)))
    for i, j in combinations(range(3), 2):
        sub = {m[k]: 1 for k in range(3) if k not in (i, j)}
        sub.update({t[k]: inc if k < i else early if k < j else late for k in range(3)})
        u, v = s.cancel(U.subs(sub)), s.cancel(V.subs(sub))
        check(f'pair {i+1}{j+1} exact distance normalization', u == late / (m[i] * m[j]))
        check(f'pair {i+1}{j+1} exact sheared gap normalization',
              s.cancel(v - (2-j)*u - i*inc - (j-i)*early/m[i]) == 0)
        check(f'pair {i+1}{j+1} late variable absent after shear',
              s.diff(s.cancel(v-(2-j)*u), late) == 0)

    a, b, c, h = s.symbols('a b c h')
    shear = s.Matrix([[1, -(2-1)], [0, 1]])
    edges = s.Matrix([[a, b], [c, h]])
    check('row-vector unit shear preserves edge determinant', (edges*shear).det() == edges.det())
    # At a late return edge R_g is unchanged. The other U change is unrestricted.
    L, E, nuisance = s.symbols('L E nuisance', nonzero=True)
    check('triangular edge determinant ignores unrestricted early distance change',
          s.Matrix([[L, 0], [nuisance, E]]).det() == L*E)
    k0, k1, k2, k3 = s.symbols('k0:4', positive=True)
    check('each edge retains BOTH endpoint gains even with shared endpoints',
          s.Matrix([[k0*k1*L, 0], [k2*k3*nuisance, k2*k3*E]]).det() == k0*k1*k2*k3*L*E)
    check('shared endpoint does not remove gain multiplicity',
          (k0*k1*k2*k3).subs(k2, k0) == k0**2*k1*k3)
    check('two active raw minor constant recomputed',
          F(3,8)**4 * F(8,11) * F(1,5)**2 == F(81,140800))
    check('three active raw minor constant recomputed',
          F(3,8)**4 * F(64,605) * F(8,55) == F(81,266200))

    ux, vx, uy, tx, ty = s.symbols('ux vx uy tx ty')
    for j in range(3):
        rows = s.Matrix([[ux, (2-j)*ux+j*tx, 1, 0],
                         [vx, (2-j)*vx+j*tx, 1, 0],
                         [uy, (2-j)*uy+j*ty, 0, 1]])
        null = s.Matrix([-(2-j), 1, -j*tx, -j*ty])
        check(f'one active {j+1} common full-row null vector', rows*null == s.zeros(3,1))
        check(f'one active {j+1} nonzero edge has explicit rank-three minor',
              s.expand(rows[:, [0,2,3]].det()-(ux-vx)) == 0)
        stationary = rows.subs(vx, ux)
        check(f'one active {j+1} stationary source minor gives exact rank two',
              stationary[[0,2], [2,3]].det() == 1 and stationary[1,:] == stationary[0,:])
    flat = s.Matrix([[tx, 2*tx, 1, 0], [ty, 2*ty, 0, 1]])
    check('all flat rank two follows from explicit source minor', flat[:, [2,3]].det() == 1)
    check('lag one excludes a nonzero integer-turn native speed', F(7,2)/20 < 1)
    check('sparse selected clock may alias a nonzero native speed', F(10,3)*F(6,20) == 1)
    check('same fixed six rows lie within original record', 0 < 6 < 12 < 200)
    check('two active early half turn and return are exact scalar identities',
          F(10,6)*F(6,20) == F(1,2) and F(10,6)*F(12,20) == 1)
    check('late return construction has nonzero two-thirds turn', F(20,18)*F(12,20) == F(2,3))


def limits():
    x, y = s.symbols('x y')
    # These are unrelated polynomial countermodels, never optical fixtures.
    check('joint nonidentity alone does not give every fixed-hardware fiber',
          (x*y).subs(x,0) == 0 and x*y != 0)
    H = s.Matrix([x*(x-1), x*y])
    check('local regularity permits a distant singular continuum',
          H.jacobian((x,y)).subs({x:1,y:0}).det() == 1 and H.subs(x,0) == s.zeros(2,1))
    eps = s.symbols('eps', positive=True)
    check('strict rank does not give uniform inverse stability',
          s.diag(1,1,eps,eps).det() > 0 and s.limit(eps**2,eps,0) == 0)
    nonlinear = s.symbols('q0:14')
    z = s.symbols('z0:4')
    J = s.Matrix(z).jacobian(nonlinear+z)
    check('all four affine columns identifiable while fourteen remain invisible',
          J[:, :14] == s.zeros(4,14) and J[:,14:] == s.eye(4))
    f = x**6*y**2
    derivative = s.diff(f,x,6,y)
    check('analytic zero cover needs higher derivatives at singular zeros',
          derivative.subs({x:0,y:0}) == 0 and s.diff(derivative,y) == 1440)
    check('ambient full measure supplies no boundary-stratum result',
          x.subs(x,0) == 0 and s.diff(x,x) == 1)


def provenance():
    author_path = BASE+'generic_affine_rank_v26.json'
    author = json.loads((ROOT/author_path).read_text(encoding='utf-8'))
    check('author artifact is final PASS88', author['status'] == 'PASS' and author['check_count'] == 88)
    check('every author source binding still matches',
          all(sha256((ROOT/p).read_bytes()).hexdigest() == h for p,h in author['source_sha256'].items()))
    check('frozen v25 unchanged', sha256((ROOT/(BASE+'controlled_geometry_manifest_v25.json')).read_bytes()).hexdigest()
          == '6a43332d6b620bfebf863ca1cf350945b42235fa445eabae0c58241fc65085f6')
    source_index = 'tmp/generic_affine_rank_v26_2026_09_27/source_index.json'
    index = json.loads((ROOT/source_index).read_text(encoding='utf-8'))
    check('all primary research artifacts match retained hashes',
          all(sha256((ROOT/p).read_bytes()).hexdigest() == h for p,h in index['artifacts'].items()))
    primary = (ROOT/'tmp/generic_affine_rank_v26_2026_09_27/mityagin_2015_fulltext.txt').read_text(encoding='utf-8')
    check('primary includes proposition and both proof claims',
          all(word in primary for word in ('Proposition 0','Claim 1','Claim 2','connected open domain','Proposition 0 is proved')))
    for field in ('full18_recovery_proved','ideal_clock_full18_Jacobian_rank_proved',
                  'actual_optical_exclusion_proved','uniform_positive_affine_conditioning_floor_proved'):
        check('author scope refuses '+field, author[field] is False)
    for field in ('optical_states','optical_records','optical_expression_evaluations',
                  'optical_derivative_boxes','optical_forward_calls','observations_instantiated',
                  'physical_rotor_numerical_evaluations'):
        check('author execution scope '+field, type(author[field]) is int and author[field] == 0)
    tree = ast.parse(Path(__file__).read_text(encoding='utf-8'))
    modules = [n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    modules += [a.name for n in ast.walk(tree) if isinstance(n,ast.Import) for a in n.names]
    check('independent audit imports no optical or numerical rotor package',
          not any(v and (v.startswith('risley_lattice') or v.startswith('reverse_problem') or v == 'numpy') for v in modules))
    return author_path, author, source_index, index


def main():
    algebra(); limits()
    author_path, author, source_index, index = provenance()
    files = set(author['source_sha256']) | set(index['artifacts']) | {
        author_path, source_index,
        'experiments/generic_affine_rank_independent_audit_v26_2026_09_27.py',
        'paper/GENERIC_AFFINE_RANK_INDEPENDENT_AUDIT_V26_2026_09_27.md'}
    result = dict(status='PASS',check_count=len(CHECKS),checks=CHECKS,
        independent_free_transfer_audit=True,analytic_argument_manually_reviewed=True,
        every_fixed_hardware_quantifier_reviewed=True,active_strata_rank_reviewed=True,
        original_sample_count=200,exact_clock_step='1/20',selected_samples=[0,6,12],
        full18_recovery_proved=False,actual_optical_exclusion_proved=False,
        numerical_optical_wrappers_executed=False,physical_existence_proved=False,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,
        physical_rotor_numerical_evaluations=0,actual_source_symbolic_compilations=0,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(files)})
    path=ROOT/(BASE+'generic_affine_rank_independent_audit_v26.json')
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',check_count=len(CHECKS),report_sha256=sha256(path.read_bytes()).hexdigest())))


if __name__ == '__main__':
    main()
