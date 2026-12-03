"""Exact cubic-jet rank at zero source offsets; no optical observations.

Uses the already independently verified total-degree-three Snell recurrence.
Only rational coefficient algebra and integer sampled-frequency labels run.
"""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

import json
from itertools import product
from pathlib import Path

import sympy as sp

from quadratic_jet_rank_control import (normal_beam_column,
                                        independent_rows_mod, determinant_mod)


def normal_odd_cubic(amplitudes, glasses, distance, gap):
    """Three linear and ten cubic position coefficients, at normal beam."""
    u = sp.symbols('u1 u2 u3')
    p1 = p3 = x1 = x3 = sp.S.Zero
    for a, n, rotor, ell in zip(amplitudes, glasses, u, (gap, gap, distance)):
        s, c = a * rotor, n - 1
        po1 = p1 + c * s
        po3 = p3 + c * p1**2 * s / (2*n) + c*p1*s**2 + n*c*s**3/2
        tg1, tg3 = p1/n, p3/n + p1**3/(2*n**3)
        to1, to3 = po1, po3 + po1**3/2
        r2 = s * (tg1 - to1)
        x3 = sp.expand(x3 + 3*tg3 + ell*to3 + (x1 + 3*tg1)*r2)
        x1 = sp.expand(x1 + 3*tg1 + ell*to1)
        p1, p3 = map(sp.expand, (po1, po3))
    powers = [(1, 0, 0), (0, 1, 0), (0, 0, 1)] + sorted(
        p for p in product(range(4), repeat=3) if sum(p) == 3)
    poly = sp.Poly(x1 + x3, *u)
    return sp.Matrix([poly.coeff_monomial(p) for p in powers]), powers


def main():
    a, n = sp.symbols('A1 A2 A3'), sp.symbols('n1 n2 n3')
    d, gap = sp.symbols('d gap')
    parameters = (*a, *n, d, gap)
    values = (sp.Rational(1,10), sp.Rational(1,8), -sp.Rational(1,12),
              sp.Rational(7,5), sp.Rational(3,2), sp.Rational(8,5),
              sp.Integer(100), sp.Integer(6))
    coefficients, powers = normal_odd_cubic(a, n, d, gap)
    jac = coefficients.jacobian(parameters).subs(dict(zip(parameters, values)))
    prime = 1_000_000_007
    rows = independent_rows_mod(jac, prime)
    assert len(rows) == 8
    minor = jac.extract(rows, range(8))
    residue = determinant_mod(minor, prime)
    assert residue != 0
    # At source=beam=0, odd coefficients depend only on the eight quantities
    # above.  Each axis's even constant/q11 rows distinguish its own p,sigma.
    beam = normal_beam_column(values[:3], values[3:6], values[6], values[7], 0)
    p_q11 = -values[0]**2 * (values[3]-1)
    even = sp.Matrix([[1, beam[0]], [p_q11, beam[4]]])
    even_det = sp.factor(even.det())
    assert even_det != 0
    # Quartic finite-record projection:129 distinct labels +3 frequency
    # derivative columns fit within the original200 consecutive samples.
    labels = [m for m in product(range(-4,5), repeat=3) if sum(map(abs,m)) <= 4]
    bins = [31*m[0] + 12*m[1] + m[2] for m in labels]
    assert len(labels) == 129 and len({b % 200 for b in bins}) == 129
    report = dict(
        scope='Exact coefficient rank and ideal-grid integer orthogonality; no optical scan or recovery',
        shape8_names=list(map(str, parameters)), shape8_values=list(map(str, values)),
        source_positions=['0','0'], beam_sines=['0','0'],
        odd_output_powers=[list(p) for p in powers], selected_rows=rows,
        selected_powers=[list(powers[i]) for i in rows],
        odd_rank=8, prime=prime, odd_minor_mod_prime=residue,
        even_2by2_exact=[[str(x) for x in even.row(i)] for i in range(2)],
        even_determinant_exact=str(even_det), full_two_axis_shape_rank=12,
        odd_jacobian_exact=[[str(x) for x in jac.row(i)] for i in range(jac.rows)],
        degree4_labels=129, degree4_DFT_bins=[31,12,1], native_samples=200,
        max_abs_DFT_bin=max(map(abs,bins)), sampled_nodes_distinct=True,
        conclusion='The full cubic physical jet is locally invertible at zero source offsets and normal incidence. This is a rank theorem, not a data-initialized inverse or finite nonlinear/noise radius.')
    target = Path(__file__).resolve().parent/'results'/'quadratic_physical_2026_09_22'/'cubic_rank.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('odd_rank','odd_minor_mod_prime','even_determinant_exact',
                                            'full_two_axis_shape_rank','degree4_labels')},indent=2))


if __name__ == '__main__':
    main()
