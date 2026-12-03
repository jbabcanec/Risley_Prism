"""Native residual Schur matrix and leading geometry-neutral obstruction.

Exact rational physical polynomial derivatives are transformed by exact
native Fourier functionals. No physical observation array is evaluated.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import sys, json, hashlib
from itertools import product
import sympy as S
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cubic_coefficient_rank_control import normal_odd_cubic
from quadratic_jet_rank_control import normal_jet, normal_beam_column, independent_rows_mod, determinant_mod
from risley_lattice.native_outer_profile import native_monomial_fourier_rows, profile_schur_jacobian


def main():
    zero_sine, _ = native_monomial_fourier_rows(((1,0,0),), (0,13,3), axis=1)
    assert zero_sine.shape == (0, 1)
    powers = ((0,0,0),(1,0,0),(0,1,0),(0,0,1),
              (2,0,0),(0,2,0),(0,0,2),(1,1,0),(1,0,1),(0,1,1))
    powers += tuple(sorted(p for p in product(range(4), repeat=3) if sum(p) == 3))
    A, n = S.symbols('A1 A2 A3'), S.symbols('n1 n2 n3')
    d, g, p = S.symbols('d g p')
    parameters = (*A, *n, d, g)
    values = (S.Rational(1,160), S.Rational(1,140), -S.Rational(1,120),
              S.Rational(7,5), S.Rational(3,2), S.Rational(8,5), S.Integer(100), S.Integer(6))
    substitution = dict(zip(parameters, values))
    odd, odd_powers = normal_odd_cubic(A, n, d, g)
    odd_jac = odd.jacobian(parameters).subs(substitution)
    source = normal_jet(A, n, d, g, p).diff(p).subs(substitution)
    beam = normal_beam_column(values[:3], values[3:6], values[6], values[7], 0)
    coefficient_jac = S.zeros(40, 12)
    for axis in (0, 1):
        for row, power in enumerate(odd_powers):
            destination = axis*20+powers.index(power)
            coefficient_jac[destination, :8] = odd_jac[row, :]
        for row in range(10):
            coefficient_jac[axis*20+row, 8+axis] = source[row]
            coefficient_jac[axis*20+row, 10+axis] = beam[row]
    bins = (31, 13, 3)
    labels = [m for m in product(range(-3,4), repeat=3) if sum(map(abs,m)) <= 3]
    assert len({sum(a*b for a,b in zip(bins,m)) % 200 for m in labels}) == len(labels) == 63
    assert min(bins) >= 3 and max(bins) <= 35 and min(abs(a-b) for a,b in ((31,13),(31,3),(13,3))) >= 5
    Tx, nx = native_monomial_fourier_rows(powers, bins, axis=0)
    Ty, ny = native_monomial_fourier_rows(powers, bins, axis=1)
    transform = S.diag(Tx, Ty)
    names = [('X', *v) for v in nx]+[('Y', *v) for v in ny]
    J = transform*coefficient_jac
    selected = [names.index(label) for label in
                [('X','DC',0),('Y','DC',0)]+[('X','cos',v) for v in bins]]
    schur = profile_schur_jacobian(J, selected)
    matrix = schur['profiled_native_jacobian']
    prime = 1_000_000_007
    rows = independent_rows_mod(matrix, prime)
    assert len(rows) == 7
    minor = matrix.extract(rows, range(7))
    residue = determinant_mod(minor, prime)
    assert residue != 0
    # Surplus Y leading features carry no first-order outer information at
    # normal beam and centered sources, even in this native cubic model.
    y_linears = [names.index(('Y','sin',b)) for b in bins]
    assert matrix[y_linears, :] == S.zeros(3, 7)
    # Exact leading-only geometry/wedge alternating updates are neutral.
    l1, l2, l3 = S.symbols('l1 l2 l3', nonzero=True)
    L = (d+2*g+3/n[1]+3/n[2], d+g+3/n[2], d)
    wedges = [ell/((ni-1)*lever) for ell,ni,lever in zip((l1,l2,l3),n,L)]
    d_new = S.cancel(l3/(wedges[2]*(n[2]-1)))
    g_new = S.cancel(l2/(wedges[1]*(n[1]-1))-d_new-3/n[2])
    assert S.simplify(d_new-d) == S.simplify(g_new-g) == 0
    alternating = S.Matrix([d_new,g_new]).jacobian([d,g])
    assert alternating == S.eye(2)
    # The first surviving pure-last curvature changes only at cubic scale
    # on the distance-compensated leading fiber.
    c3 = d*(n[2]-1)*(n[2]**2-n[2]+1)*wedges[2]**3/2
    expected = -(n[2]**2-n[2]+1)*l3**3/((n[2]-1)**2*d**3)
    assert S.factor(S.diff(c3,d)-expected) == 0
    paths = [Path(__file__), ROOT/'risley_lattice/native_outer_profile.py',
             ROOT/'experiments/cubic_coefficient_rank_control.py',
             ROOT/'experiments/quadratic_jet_rank_control.py']
    report = dict(status='PASS',
        scope='Exact cubic-polynomial native-feature profile derivative, not full optical recovery',
        shape_values=list(map(str,values)), source_positions=['0','0'], beam_sines=['0','0'],
        native_sample_count=200, native_DFT_bins=bins,
        candidate_frequencies_Hz=['31/10','13/10','3/10'],
        fits_declared_absolute_speed_class=True,
        degree3_lattice_nodes_distinct=63,
        selected_inner_native_features=[names[r] for r in selected],
        inner_physical_columns=['A1','A2','A3','px','py'],
        outer_physical_columns=['n1','n2','n3','d','g','sigma_x','sigma_y'],
        inner_native_block_determinant=str(S.factor(schur['inner_block'].det())),
        profiled_rank=7, additional_native_features=[names[r] for r in rows],
        profiled_minor_mod_prime=residue, prime=prime,
        profiled_minor_exact=[[str(v) for v in minor.row(i)] for i in range(7)],
        surplus_Y_leading_profile_derivative_is_zero=True,
        leading_geometry_alternation_jacobian=[['1','0'],['0','1']],
        first_distance_profile_information='Pure-last cubic derivative = -(n3^2-n3+1)*l3^3/((n3-1)^2*d^3)',
        global_outer_contraction_proved=False,
        full_model_local_minor_transfer_proved=False,
        data_only_outer_initializer_proved=False,
        optical_record_evaluations=0,
        hashes={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    destination = ROOT/'experiments/results/constructive_turbo_2026_09_22/native_outer_profile.json'
    destination.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('status','profiled_rank','additional_native_features',
          'profiled_minor_mod_prime','surplus_Y_leading_profile_derivative_is_zero',
          'leading_geometry_alternation_jacobian','optical_record_evaluations')},indent=2))


if __name__ == '__main__':
    main()
