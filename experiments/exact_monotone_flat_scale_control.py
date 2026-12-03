"""General symbolic flat-angle normalization identities; no optical records."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.broad_wedge_flat_gain import flat_gain_wedge_box


def symbolic_controls():
    import sympy as sp
    a, a0, B, B0, V0, T, R, q, c, s, n = sp.symbols('a a0 B B0 V0 T R q c s n')
    def on_circle(expression):
        num = sp.cancel(expression).as_numer_denom()[0]
        return sp.rem(num, s*s+c*c-1, s).expand() == 0
    assert on_circle(a*c+B*s-a0-(a-a0-a*s*s/(1+c)+B*s))
    assert sp.expand((B0-T)*(B0+T)-(q-a0)*(q+a0)).subs(
        {B0**2:n*n-a0*a0, T**2:n*n-q*q}).expand() == 0
    assert sp.expand((V0-R)*(V0+R)-(q-a0)*(q+a0)).subs(
        {V0**2:1-a0*a0, R**2:1-q*q}).expand() == 0
    factor = (1+(B0-T+V0-R)/(T+R))*(1+(V0-R)/R)*(1+s*s/(c*(1+c)))
    assert on_circle(factor-(B0+V0)*V0/((T+R)*c*R))
    assert on_circle((B0-B+B*s*s/(1+c)+a*s)-(B0-B*c+a*s))
    squared_difference = V0*V0-R*R
    additive_defect = ((B0-T)*V0+squared_difference*(1+T/(V0+R))
                       +R*(T+R)*s*s/(1+c))
    assert on_circle(additive_defect-((B0+V0)*V0-(T+R)*c*R))
    quotient_denominator = 1-((B0-T)+(V0-R))/(B0+V0)
    assert sp.cancel(quotient_denominator-(T+R)/(B0+V0)) == 0
    assert sp.cancel((1+(V0-R)/R)/(c*quotient_denominator)
                     -(B0+V0)*V0/((T+R)*c*R)) == 0
    assert sp.cancel(factor.subs({T:B0, R:V0, s:0, c:1})-1) == 0
    k = sp.symbols('k', positive=True)
    K = (n*n-1)/((B0+V0)*V0)
    numerator = sp.cancel(K-(B0/V0-1)).as_numer_denom()[0]
    assert sp.expand(numerator).subs(B0**2, n*n-a0*a0).subs(V0**2, 1-a0*a0).expand() == 0
    t = sp.symbols('t', real=True)
    assert sp.expand((n*n-a0*a0)/(1-a0*a0)-(n*n+(n*n-1)*t*t)).subs(
        a0*a0, t*t/(1+t*t)).cancel() == 0
    tx, ty = sp.symbols('tx ty', real=True)
    kx, ky = sp.sqrt(n*n+(n*n-1)*tx*tx), sp.sqrt(n*n+(n*n-1)*ty*ty)
    logder = sp.diff(sp.log((ky-1)/(kx-1)), n)
    expected = n/(n*n-1)*(1/ky-1/kx)
    assert sp.simplify(logder-expected) == 0
    fallback = (1+sp.Rational(6,5)*(n-1))**2-(274*n*n-49)/225
    assert sp.factor(fallback-2*(n-1)*(25*n-29)/225) == 0
    return dict(general_stable_difference_identities=3,
                exact_three_factor_own_normalization=True,
                incoming_glass_additive_and_quotient_identities=True,
                own_creation_value_one_at_all_wedges_zero=True,
                K_equals_flat_k_minus_one=True,
                shared_index_log_ratio_derivative=True,
                uniform_six_fifths_factorization=True)


def rational_bounds():
    ctx = DyadicContext(160)
    sine, cosine = ctx.sincos_turns(F(25, 360))
    tangent = sine/cosine
    assert tangent.upper < F(7, 15)
    nlo, tmax = F(13, 10), F(7, 15)
    kmax = ctx.interval(nlo*nlo+(nlo*nlo-1)*tmax*tmax).sqrt()
    ratio = (kmax-1)/(nlo-1)
    assert ratio.upper < F(1189, 1000) < F(6, 5)
    # The simple fallback is positive throughout n>=13/10, without a
    # square-root interval subdivision or independent X/Y index choices.
    assert 2*(nlo-1)*(25*nlo-29)/225 > 0
    return dict(native_25_degree_tangent_upper=tangent.upper,
        exact_tangent_cap=tmax, common_index_sharp_ratio_upper=ratio.upper,
        convenient_ratio_cap=F(6,5), sharper_ratio_cap=F(1189,1000),
        native_index_lower=nlo,
        no_claim_that_XY_flat_scales_cancel=True)


def main():
    broad_flat = flat_gain_wedge_box(((F(13,10),F(9,5)),)*3,
        (50,200),(2,15),(-F(3,7),F(3,7)),0,source_interval=(-5,5),bits=128)
    assert broad_flat['own_flat_normalized_angular_ratio_intervals'] == ((1,1),)*3
    report = dict(status='PASS', symbolic=symbolic_controls(), bounds=rational_bounds(),
        broad_flat_kernel_own_ratios=broad_flat['own_flat_normalized_angular_ratio_intervals'],
        broad_flat_kernel_physical_gain_intervals=broad_flat['physical_flat_angular_gain_intervals'],
        broad_flat_kernel_minimum_margin=broad_flat['minimum_physical_margin'],
        optical_record_evaluations=0,
        scope='Flat own-angle normalization and same-glass X/Y scale conversion, not a gain-cover certificate.')
    paths = ('experiments/exact_monotone_flat_scale_control.py', 'risley_lattice/validated_arithmetic.py',
             'risley_lattice/broad_wedge_flat_gain.py', 'risley_lattice/monotone_prism_bounds.py')
    report['source_sha256'] = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
    output = ROOT/'experiments/results/constructive_turbo_2026_09_22/exact_monotone_flat_scale.json'
    output.write_text(json.dumps(serializable(report), indent=2)+'\n', encoding='utf-8')
    print('PASS: general flat-scale identities and same-glass 6/5 ratio; no optical records.')


if __name__ == '__main__':
    main()
