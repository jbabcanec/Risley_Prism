"""High-precision conditioning diagnostic for a fixed last-prism slice.

Synthetic algebra control only: no archive, battery, optimization, recovery
counts, or rank certificate. Singular values describe this particular linear
coefficient readout, not an impossibility result for the physical inverse.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import json
from pathlib import Path
import time
import mpmath as mp


def cheb4(x):
    return [mp.mpf(1), x, 2*x*x-1, 4*x**3-3*x, 8*x**4-8*x*x+1]


def dcheb4(x):
    return [mp.mpf(0), mp.mpf(1), 4*x, 12*x*x-3, 32*x**3-16*x]


def response(u):
    A, sigma, kappa, d, Q = mp.mpf(1)/5, mp.mpf(3)/13, mp.mpf(20)/13, mp.mpf(100), mp.mpf(2)
    tau = sigma/kappa
    w = mp.sqrt(1-A*A*u*u)
    m = A*u/w
    q = (sigma+kappa*m)/mp.sqrt(1+m*m)
    assert abs(q) < 1
    cosc = mp.sqrt(1-q*q)
    direction_denom = cosc+m*q
    N = 1-m*tau
    assert direction_denom > 0 and N > 0
    t = (q-m*cosc)/direction_denom
    pe = Q/N
    remaining = d-m*pe
    assert remaining > 0
    X = d*t+Q*(1-m*t)/N
    return X, {'tir_margin': 1-abs(q), 'direction_denom': direction_denom,
               'entry_denom': N, 'remaining_distance': remaining}


def physical_response(u, A, n, sigma, d, Q):
    kappa = mp.sqrt(n*n-sigma*sigma)
    tau = sigma/kappa
    m = A*u/mp.sqrt(1-A*A*u*u)
    q = (sigma+kappa*m)/mp.sqrt(1+m*m)
    cosc = mp.sqrt(1-q*q)
    t = (q-m*cosc)/(cosc+m*q)
    return d*t+Q*(1-m*t)/(1-m*tau)


def physical_diagnostic(nodes, output_scale):
    params = [mp.mpf(1)/5, mp.sqrt(409)/13, mp.mpf(3)/13, mp.mpf(100), mp.mpf(2)]
    scales = [mp.mpf('0.31'), mp.mpf('0.5'), mp.mpf(1), mp.mpf(150), mp.mpf(50)]
    rows=[]
    for u in nodes:
        row=[]
        for j in range(5):
            def vary(value):
                p = params.copy()
                p[j] = value
                return physical_response(u,*p)
            row.append(mp.diff(vary,params[j]))
        rows.append(row)
    J = mp.matrix(rows)/mp.sqrt(len(nodes))
    _, native, _ = mp.svd(J,full_matrices=False)
    Jscaled = mp.matrix([[J[i,j]*scales[j]/output_scale for j in range(5)] for i in range(len(nodes))])
    _, scaled, _ = mp.svd(Jscaled,full_matrices=False)
    fmt=lambda x:mp.nstr(x,24)
    return {
        'coordinates':['A','n','sigma','d','Q'],
        'row_normalization':'1/sqrt(n_points), hence output RMS per unit parameter change',
        'native_parameter_raw_output_singular_values':[fmt(x) for x in native],
        'native_condition':fmt(native[0]/native[4]),
        'declared_parameter_scales':[fmt(x) for x in scales],
        'declared_scales_note':'Requested diagnostic coordinate scales; not a new physical prior or a certified uncertainty box.',
        'range_scaled_output_half_range_normalized_singular_values':[fmt(x) for x in scaled],
        'range_scaled_condition':fmt(scaled[0]/scaled[4]),
        'scope':'High-precision local differential sensitivity only, not a finite-noise guarantee, Fisher inference, or global uniqueness test.'
    }


def diagnostic(label, nodes):
    start = time.perf_counter()
    evaluated = [response(u) for u in nodes]
    xs = [v[0] for v in evaluated]
    center, scale = (max(xs)+min(xs))/2, (max(xs)-min(xs))/2
    z = [(x-center)/scale for x in xs]
    rows, derivs = [], []
    for u, zz in zip(nodes, z):
        vv = cheb4(2*u*u-1)
        xx, dx = cheb4(zz), dcheb4(zz)
        rows.append([vv[i]*xx[j] for i in range(5) for j in range(5)])
        derivs.append([vv[i]*dx[j] for i in range(5) for j in range(5)])
    n = len(nodes)
    norms = [mp.sqrt(mp.fsum(rows[l][j]**2 for l in range(n))) for j in range(25)]
    M = mp.matrix([[row[j]/norms[j] for j in range(25)] for row in rows])
    D = mp.matrix([[row[j]/norms[j] for j in range(25)] for row in derivs])
    U, s, V = mp.svd(M, full_matrices=False)
    null = mp.matrix([V[24,j] for j in range(25)])
    residual = mp.norm(M*null)
    g = D*null
    # Linearized least-singular-vector change in the unit-vector gauge:
    # delta c = -M^+ diag(D c) delta z, with the exact null mode omitted.
    pseudo = mp.matrix(25,n)
    for i in range(25):
        for l in range(n):
            pseudo[i,l] = mp.fsum(V[j,i]*U[l,j]/s[j] for j in range(24))
    B = mp.matrix([[pseudo[i,l]*g[l] for l in range(n)] for i in range(25)])
    orientation_linf_amplification = max(mp.fsum(abs(B[i,l]) for l in range(n)) for i in range(25))
    # A coarse deterministic bound for ||delta M||_2 from |delta z_l|<=eta_z.
    # |T_i|<=1 and |T_j'|<=j^2 on the normalized output interval.
    matrix_lipschitz = mp.sqrt(n*mp.fsum(mp.mpf(j)**4/norms[5*i+j]**2 for i in range(5) for j in range(5)))
    eta_abs = mp.mpf('1e-5')*max(abs(x) for x in xs)
    eta_z = eta_abs/scale
    fmt = lambda x: mp.nstr(x, 24)
    out = {
        'label': label, 'n_points': n,
        'distinct_squared_tilts': len(set(mp.nstr(u*u, mp.mp.dps) for u in nodes)),
        'output_center': fmt(center), 'output_half_range': fmt(scale),
        'min_output': fmt(min(xs)), 'max_output': fmt(max(xs)),
        'sigma_1': fmt(s[0]), 'sigma_24': fmt(s[23]), 'sigma_25_numeric_zero': fmt(s[24]),
        'singular_values': [fmt(q) for q in s],
        'condition_on_nonzero_subspace': fmt(s[0]/s[23]),
        'unit_coefficient_residual_to_change_amplification': fmt(1/s[23]),
        'unit_nullvector_residual': fmt(residual),
        'coarse_matrix_lipschitz_per_normalized_output_error': fmt(matrix_lipschitz),
        'coarse_gap_noise_scale_normalized_output': fmt(s[23]/matrix_lipschitz),
        'linearized_coefficient_linf_per_output_linf': fmt(orientation_linf_amplification),
        'example_allowance_absolute_1e_minus5_of_max_output': fmt(eta_abs),
        'example_allowance_normalized_output': fmt(eta_z),
        'linearized_coefficient_linf_at_example_allowance': fmt(orientation_linf_amplification*eta_z),
        'guards_min': {key: fmt(min(v[1][key] for v in evaluated)) for key in evaluated[0][1]},
        'physical_five_parameter_jacobian': physical_diagnostic(nodes,scale),
        'seconds': time.perf_counter()-start,
        'interpretation': 'Numerical conditioning diagnostic only. The last singular value is numerical zero, not a proof. The linearized coefficient change is not a finite-error certificate when large.'
    }
    print(label, 'sigma24='+out['sigma_24'], 'linearized_noise_gain='+out['linearized_coefficient_linf_per_output_linf'], flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dps', type=int, default=80)
    args = parser.parse_args()
    mp.mp.dps = args.dps
    cases = [
        ('33_positive_uniform_u', [mp.mpf(i)/32 for i in range(33)]),
        ('66_signed_pairs_uniform_magnitude', [sgn*mp.mpf(i)/33 for i in range(1,34) for sgn in (-1,1)])
    ]
    out = {
        'precision_decimal_digits': args.dps,
        'parameters': {'A':'1/5','sigma':'3/13','kappa':'20/13','d':'100','Q':'2'},
        'basis': 'T_i(2u^2-1) T_j((X-center)/half_range), i,j=0..4; each column normalized to Euclidean norm one',
        'scope': 'One fixed rational synthetic optical curve; no archive, optimizer, battery, or physical-family impossibility claim.',
        'cases': [diagnostic(label,nodes) for label,nodes in cases]
    }
    dest = Path(__file__).resolve().parent/'results'/'last_prism_implicit_2026_09_22'/'conditioning.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')
    print(str(dest), flush=True)


if __name__ == '__main__':
    main()
