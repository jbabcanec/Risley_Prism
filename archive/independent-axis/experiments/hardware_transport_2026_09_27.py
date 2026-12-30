"""Free identities and scalar envelope arithmetic; zero optical evaluations."""
from fractions import Fraction as Q
from pathlib import Path
from hashlib import sha256
import json
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/results/universal_attack_2026_09_27'


def main():
    checks = []

    def check(name, value):
        assert value, name
        checks.append(name)

    def rat(x):
        return sp.Rational(x.numerator, x.denominator)

    # Free symbols only: no index, direction or ray state is instantiated.
    a, B, c, s, q, R, n = sp.symbols('a B c s q R n')
    b = q*c-R*s
    v = q*s+R*c
    T = B*c-a*s
    check('free outgoing index derivative', sp.cancel(
        n*s/B*(c+q*s/R)-n*s*v/(B*R)) == 0)
    check('free vertical index derivative', sp.cancel(
        n*s/B*(s-q*c/R)+n*s*b/(B*R)) == 0)
    check('free root relation in multiplier derivative',
          sp.expand(-q*v+b*R+s*(q*q+R*R)) == 0)
    log_derivative = n/B**2-n*q*s/(B*R**2)+n*b*s/(B*R*v)-n*c/(B*T)
    proposed = -n*(a*s/(B**2*T)+s**2/(B*R**2*v))
    numerator = sp.fraction(sp.cancel(log_derivative-proposed))[0]
    check('multiplier identity modulo exact unit-circle relation',
          sp.rem(numerator, R**2+q**2-1, R) == 0)

    d, g = sp.symbols('d g', positive=True)
    U = Q(11, 8); D0 = Q(37, 256); nmax = Q(29, 16)
    cap = (Q(7, 16), Q(7, 12), Q(3, 4))
    Bs = (Q(6, 5), Q(8, 7), Q(21, 20))
    Rs = (Q(11, 15), Q(9, 16), Q(1, 5))
    Vs = (Q(13, 16), Q(2, 3), Q(2, 5))
    ms = (Q(3072, 3577), Q(55296, 69445), Q(57344, 100589))
    qc = (sp.Rational(285, 32), sp.Rational(3527, 256)+sp.Rational(7, 9)*g,
          sp.Rational(302299, 14336)+sp.Rational(1115, 504)*g)
    ell = (g, g, d)
    js = tuple(3/Bs[i]*(1+(cap[i]/Bs[i])**2) for i in range(3))
    E = [sp.Integer(0)]*4
    for i in range(2, -1, -1):
        Z = U**(2-i)
        E[i] = sp.expand(rat(Z*U*js[i]) + rat(Z/(ms[i]*Vs[i]**3))
                        *(ell[i]+rat(D0)*qc[i])+E[i+1]/rat(ms[i]))
        poly = sp.Poly(E[i], d, g)
        check(f'adjoint {i} affine positive coefficients',
              poly.total_degree() == 1 and all(x > 0 for x in poly.coeffs()))

    exact = []
    for i, limit in enumerate((12, 12, 10)):
        tmin = Bs[i]*Q(99, 100)-cap[i]/8
        check(f'positive glass projection denominator {i}', tmin > 0)
        mn = U*nmax*(cap[i]/(8*Bs[i]**2*tmin)+1/(64*Bs[i]*Rs[i]**2*Vs[i]))
        Z = U**(2-i)
        H = sp.expand(rat(Z*mn)*qc[i]+rat(Z*3*U*cap[i]*nmax/Bs[i]**3)
                      +rat(nmax/(8*Bs[i]*Rs[i]))*(rat(Z/Vs[i]**2)*ell[i]+E[i+1]))
        poly = sp.Poly(H, d, g)
        check(f'index {i} affine positive numerator',
              poly.total_degree() == 1 and all(x > 0 for x in poly.coeffs()))
        # Affine nonnegative coefficients justify the whole-rectangle maximum.
        top = H.subs({d: 50, g: 15})/50
        check(f'index {i} whole-prior normalized cap', 0 < top < limit)
        for dv in (50, 87, 200):
            for gv in (2, 7, 15):
                check(f'index envelope monotonic check {i} {dv} {gv}',
                      H.subs({d: dv, g: gv})/dv <= top)
        exact.append(str(top))

    beam = E[0]+rat(6*U**3*(1+Q(15, 32)**2))
    beam_top = beam.subs({d: 50, g: 15})/50
    check('beam affine numerator positive', all(x > 0 for x in sp.Poly(beam, d, g).coeffs()))
    check('beam whole-prior radian cap', 0 < beam_top < 52)
    check('beam degree conversion', Q(52)*Q(22, 7)/180 == Q(286, 315))
    check('shared gap exact upper coefficient', U**2*Q(7, 9)+U*Q(8, 7) == Q(12265, 4032))
    check('distance slope coefficient', Q(29, 32)/Q(2, 5) == Q(145, 64))

    # Independent free forward/adjoint chain composition for an index column.
    M = sp.symbols('M1:4', positive=True)
    K = sp.symbols('K1:4')  # local derivative of position in incoming sine
    L = sp.symbols('L1:4')  # local position derivative in that prism's index
    V = sp.symbols('V1:4')  # local outgoing sine derivative in that index
    adj = [sp.Integer(0)]*4
    for i in range(2, -1, -1):
        adj[i] = sp.prod(M[i+1:])*K[i]+adj[i+1]/M[i]
    for j in range(3):
        dp, da = L[j], V[j]
        for i in range(j+1, 3):
            dp, da = M[i]*dp+K[i]*da, da/M[i]
        expected = sp.prod(M[j+1:])*L[j]+adj[j+1]*V[j]
        check(f'free downstream index propagation {j}', sp.cancel(dp-expected) == 0)

    sources = [
        'paper/HARDWARE_TRANSPORT_2026_09_27.md',
        'experiments/hardware_transport_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
        'risley_lattice/model.py',
    ]
    report = {
        'status': 'PASS', 'check_count': len(checks), 'checks': checks,
        'glass_normalized_rational_envelopes': exact,
        'beam_normalized_radian_rational_envelope': str(beam_top),
        'glass_caps': [12, 12, 10], 'beam_radian_cap': 52,
        'beam_degree_cap': '286/315', 'distance_cap': '145/64', 'gap_cap': '12265/4032',
        'optical_numerical_evaluations': 0, 'observations_instantiated': 0,
        'scope': 'Forward continuity only; no observed exclusion or outer inverse claim.',
        'source_sha256': {p: sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
    }
    target = BASE/'hardware_transport.json'
    target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'report': str(target)}))


if __name__ == '__main__':
    main()
