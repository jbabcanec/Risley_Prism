"""Exact algebra for the seven-coordinate residual after native profiling.

This module consumes derivative/coefficient matrices; it never evaluates
an optical observation. A nonzero Schur minor is a local certificate only,
not a global initializer or a proof that observed residuals are feasible.
"""
from math import comb
import sympy as S


def native_monomial_fourier_rows(powers, bins=(31, 13, 3), *, sample_count=200,
                                axis=0):
    """Exact native DC/cosine/sine feature functionals on monomials.

    Rotor phases are zero. X uses cosines; Y uses sines. The returned rows
    are exact discrete Fourier coefficients of the polynomial columns on
    all sample_count original native nodes, including modulo aliases.
    Columns are raw monomials, never unobserved coefficients called data.
    No sample values are generated.
    """
    if (axis not in (0, 1) or len(bins) != 3
            or any(S.sympify(v).is_Integer is not True for v in bins)
            or not isinstance(sample_count, int) or sample_count <= 0 or sample_count % 2):
        raise ValueError('Expected X/Y, three integer bins and an even count')
    powers = tuple(powers)
    transforms = []
    for power in powers:
        if len(power) != 3:
            raise ValueError('Expected three monomial powers')
        terms = {0: S.S.One}
        for p, frequency in zip(power, bins):
            if p < 0 or int(p) != p:
                raise ValueError('Nonnegative integer powers required')
            base = {}
            for k in range(p+1):
                shift = (p-2*k)*frequency
                c = S.Rational(comb(p, k), 2**p)
                if axis:
                    c *= (-1)**k/S.I**p
                base[shift] = base.get(shift, S.S.Zero)+c
            updated = {}
            for a, c in terms.items():
                for b, d in base.items():
                    node = (a+b) % sample_count
                    updated[node] = updated.get(node, S.S.Zero)+c*d
            terms = updated
        transforms.append(terms)
    rows, names = [], []
    for mode in range(sample_count//2+1):
        cosine = [S.simplify((1 if mode in (0, sample_count//2) else 2)*
                             S.re(t.get(mode, S.S.Zero))) for t in transforms]
        if any(cosine):
            rows.append(cosine); names.append(('DC' if mode == 0 else 'cos', mode))
        if mode not in (0, sample_count//2):
            sine = [S.simplify(-2*S.im(t.get(mode, S.S.Zero))) for t in transforms]
            if any(sine):
                rows.append(sine); names.append(('sin', mode))
    return (S.Matrix(rows) if rows else S.zeros(0, len(powers))), tuple(names)


def profile_schur_jacobian(feature_jacobian, selected_rows,
                           inner_columns=(0, 1, 2, 8, 9),
                           outer_columns=(3, 4, 5, 6, 7, 10, 11)):
    """Derivative of all features after matching selected inner features.

    On an interior exact feature fiber, Dx/Dh=-(P Fx)^(-1) P Fh.
    Thus the remaining native feature derivative is Fh-Fx(P Fx)^(-1)PFh.
    Boundary active sets or noisy projection fixed points require their
    own derivative treatment and are not silently treated as exact fibers.
    """
    J = S.Matrix(feature_jacobian)
    selected = tuple(selected_rows)
    if len(selected) != len(inner_columns):
        raise ValueError('Selected feature and inner dimensions must agree')
    inner = J[:, tuple(inner_columns)]
    outer = J[:, tuple(outer_columns)]
    block = inner[list(selected), :]
    if block.det() == 0:
        raise ValueError('The selected native inner derivative is singular')
    correction = block.inv()*outer[list(selected), :]
    schur = outer-inner*correction
    assert schur[list(selected), :] == S.zeros(len(selected), len(outer_columns))
    return dict(inner_block=block, inner_response=-correction,
                profiled_native_jacobian=schur,
                local_exact_interior_fiber_only=True,
                remaining_hardware_dimension=len(outer_columns),
                global_entry_or_recovery_proved=False,
                optical_record_evaluations=0)
