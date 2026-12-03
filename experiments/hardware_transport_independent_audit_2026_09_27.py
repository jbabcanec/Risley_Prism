"""Independent free differential algebra and rational majorant audit.

No optical states, observations or numerical optical APIs are evaluated.
The forward propagation below propagates scalar inequality coefficients,
not rays, parameter points, optical derivatives or expression boxes.
"""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib
import json

import sympy as sp

ROOT = Path(__file__).resolve().parents[1]


def plus(*values):
    return tuple(sum(value[i] for value in values) for i in range(3))


def times(coefficient, value):
    return tuple(F(coefficient)*x for x in value)


def constant(value):
    return F(value), F(0), F(0)


def at(value, d, g):
    return value[0]+value[1]*d+value[2]*g


def main():
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def zero(name, expression):
        check(name, sp.cancel(expression) == 0)

    a, B, c, s, q, R, n = sp.symbols('a B c s q R n', nonzero=True)
    T, b, v = B*c-a*s, q*c-R*s, q*s+R*c
    M = B*R/(v*T)
    # Derive all local jets in source order, rather than inserting a log-M jet.
    Bn = n/B
    qn, Tn = s*Bn, c*Bn
    Rn = -q*qn/R
    bn, vn = c*qn-s*Rn, s*qn+c*Rn
    Mn = ((Bn*R+B*Rn)*v*T-B*R*(vn*T+v*Tn))/(v*T)**2
    PP, ell = sp.symbols('P ell')
    circles = sp.groebner([c*c+s*s-1, q*q+R*R-1], c, q, s, R, a, B, n, PP, ell)

    def circle_zero(name, expression):
        numerator = sp.cancel(expression).as_numer_denom()[0]
        check(name, circles.reduce(sp.expand(numerator))[1] == 0)

    zero('free outgoing index jet from the primitive chain', bn-n*s*v/(B*R))
    zero('free vertical index jet from the primitive chain', vn+n*s*b/(B*R))
    circle_zero('independent quotient-rule multiplier index identity',
                Mn+M*n*(a*s/(B**2*T)+s**2/(B*R**2*v)))
    circle_zero('unit ray differentiates slope without lost vertical factor',
                (bn*v-b*vn)/v**2-bn/v**3)
    zero('glass plate derivative at fixed incoming sine', sp.diff(3*a/B, B)*Bn+3*a*n/B**3)
    Q = PP+3*a/B
    source_jet = Mn*Q+M*sp.diff(3*a/B, B)*Bn+ell*(bn*v-b*vn)/v**2
    stated_jet = Mn*Q-3*M*a*n/B**3+ell*n*s/(B*R*v**2)
    circle_zero('full local position index jet', source_jet-stated_jet)

    # All entries below are whole-domain envelope constants.
    U, D0, nmax = F(11, 8), F(37, 256), F(29, 16)
    acap = (F(7, 16), F(7, 12), F(3, 4))
    Bmin = (F(6, 5), F(8, 7), F(21, 20))
    Rmin = (F(11, 15), F(9, 16), F(1, 5))
    Vmin = (F(13, 16), F(2, 3), F(2, 5))
    m = (F(3072, 3577), F(55296, 69445), F(57344, 100589))
    check('native glass endpoints retain all binary64 values', F(1.3) > F(13, 10) and F(1.8) < nmax)
    check('rational face cosine floor', F(99, 100)**2 < F(63, 64))
    contact = ((F(285, 32), F(0), F(0)),
               (F(3527, 256), F(0), F(7, 9)),
               (F(302299, 14336), F(0), F(1115, 504)))
    air = ((F(0), F(0), F(1)), (F(0), F(0), F(1)), (F(0), F(1), F(0)))
    plate = tuple(3/Bmin[i]*(1+(acap[i]/Bmin[i])**2) for i in range(3))
    # Local inequality |dP'| <= U|dP|+K_i|da|, |da'| <= |da|/m_i.
    K = tuple(plus(constant(U*plate[i]), times(1/(m[i]*Vmin[i]**3),
                    plus(air[i], times(D0, contact[i])))) for i in range(3))
    tops = []
    for j in range(3):
        Tmin = F(99, 100)*Bmin[j]-acap[j]/8
        check(f'index {j+1} denominator lower bound positive', Tmin > 0)
        multiplier_jet = U*nmax*(acap[j]/(8*Bmin[j]**2*Tmin)
                                +1/(64*Bmin[j]*Rmin[j]**2*Vmin[j]))
        direction_jet = nmax/(8*Bmin[j]*Rmin[j])
        dp = plus(times(multiplier_jet, contact[j]),
                  constant(3*U*acap[j]*nmax/Bmin[j]**3),
                  times(direction_jet/Vmin[j]**2, air[j]))
        da = direction_jet
        # Independent forward majorants through the remaining stages.
        for i in range(j+1, 3):
            dp, da = plus(times(U, dp), times(da, K[i])), da/m[i]
        check(f'index {j+1} final affine majorant positive', all(x > 0 for x in dp))
        corner_values = [at(dp, d, g)/d for d, g in product((50, 200), (2, 15))]
        top = at(dp, 50, 15)/50
        tops.append(top)
        check(f'index {j+1} normalized rectangle maximum', top == max(corner_values))
        check(f'index {j+1} whole-region monotonicity coefficients', dp[0] > 0 and dp[2] >= 0)
        check(f'index {j+1} independent rounded upper bound', top < (12, 12, 10)[j])

    # Beam: initial position derivative includes 6 sec^2 beta, not only sine.
    beam_dp, beam_da = constant(6*(1+F(15, 32)**2)), F(1)
    for i in range(3):
        beam_dp, beam_da = plus(times(U, beam_dp), times(beam_da, K[i])), beam_da/m[i]
    beam_top = at(beam_dp, 50, 15)/50
    check('beam majorant includes positive initial/source contribution', all(x > 0 for x in beam_dp))
    check('beam normalized whole-rectangle maximum', beam_top == max(at(beam_dp, d, g)/d for d, g in product((50, 200), (2, 15))))
    check('independent beam radian cap', beam_top < 52)
    check('exact beam degree conversion', F(52)*F(22, 7)/180 == F(286, 315))
    beta = sp.symbols('beta', real=True)
    pp = sp.symbols('p')
    zero('initial beam position chain includes initial distance six', sp.trigsimp(sp.diff(pp+6*sp.tan(beta), beta)-6/sp.cos(beta)**2))
    zero('initial beam direction chain', sp.diff(sp.sin(beta), beta)-sp.cos(beta))

    # Free affine transfer composition, not chosen optical coefficients.
    d, g = sp.symbols('d g')
    Ms = sp.symbols('M1:4')
    slopes = sp.symbols('t1:4')
    plates = sp.symbols('plate1:4')
    start = sp.symbols('P0')
    position = start
    for Mi, pl, slope, airlength in zip(Ms, plates, slopes, (g, g, d)):
        position = Mi*(position+pl)+airlength*slope
    zero('final distance derivative is the last slope only', sp.diff(position, d)-slopes[2])
    zero('shared gap derivative includes both gap occurrences', sp.diff(position, g)-Ms[2]*(Ms[1]*slopes[0]+slopes[1]))
    check('shared gap rational envelope', U**2*F(7, 9)+U*F(8, 7) == F(12265, 4032))
    check('last distance rational slope envelope', F(29, 32)/F(2, 5) == F(145, 64))

    author_path = ROOT/'experiments/results/universal_attack_2026_09_27/hardware_transport.json'
    author = json.loads(author_path.read_text(encoding='utf-8'))
    check('independent forward majorants equal author index envelopes', [str(x) for x in tops] == author['glass_normalized_rational_envelopes'])
    check('independent forward majorant equals author beam envelope', str(beam_top) == author['beam_normalized_radian_rational_envelope'])
    check('author explicit hardware constants match audited result', author['glass_caps'] == [12, 12, 10] and author['beam_radian_cap'] == 52 and author['beam_degree_cap'] == '286/315')

    # Free nonnegative radius arithmetic for both-axis hardware composition.
    dn = sp.symbols('dn1:4', nonnegative=True)
    dbx, dby, dd, dg, dmax = sp.symbols('dbx dby dd dg dmax', nonnegative=True)
    shared = dmax*(12*dn[0]+12*dn[1]+10*dn[2])+sp.Rational(145, 64)*dd+sp.Rational(12265, 4032)*dg
    ex = shared+dmax*sp.Rational(286, 315)*dbx
    ey = shared+dmax*sp.Rational(286, 315)*dby
    zero('both-axis maximum shares all non-beam terms', (ex-ey)-dmax*sp.Rational(286, 315)*(dbx-dby))
    check('hardware envelope is monotone in all nonnegative differences', all(sp.diff(ex, coordinate) >= 0 for coordinate in (*dn, dbx, dd, dg)))
    zero('zero differences yield zero nonstrict envelope', ex.subs({**{v: 0 for v in dn}, dbx: 0, dd: 0, dg: 0}))

    paths = [
        'paper/HARDWARE_TRANSPORT_2026_09_27.md',
        'experiments/hardware_transport_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/hardware_transport.json',
        'paper/HARDWARE_TRANSPORT_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/hardware_transport_independent_audit_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/RAY_TRANSFER_ELIMINATION.md',
    ]
    report = {
        'status': 'PASS', 'checks': len(checks), 'check_names': checks,
        'scope': 'Independent free differential algebra and forward scalar-majorant composition only.',
        'optical_states': 0, 'optical_records': 0, 'optical_expression_evaluations': 0,
        'optical_derivative_boxes': 0, 'optical_forward_calls': 0,
        'glass_caps': [12, 12, 10], 'beam_radian_cap': 52,
        'beam_degree_cap': '286/315', 'distance_cap': '145/64', 'gap_cap': '12265/4032',
        'independent_index_rational_envelopes': [str(x) for x in tops],
        'independent_beam_rational_envelope': str(beam_top),
        'outer_identifiability_proved': False, 'observed_exclusion_proved': False,
        'sources': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
    }
    destination = ROOT/'experiments/results/universal_attack_2026_09_27/hardware_transport_independent_audit.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'report': str(destination)}))


if __name__ == '__main__':
    main()
