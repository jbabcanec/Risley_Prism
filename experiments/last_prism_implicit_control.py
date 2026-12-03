"""Exact algebra controls for the last-prism implicit inverse, 2026-09-22.

This checks identities, not recovery from an observed scan. No archived data,
optimizer, full18 solve, or truth-based initialization of a solver is used.
The response has a fixed incoming ray and a variable last-prism tilt.
Run from the repository root. Symbolic checks use exact rational arithmetic;
the optional high-precision inverse checks are explicitly numerical controls.
"""
import os

for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
import json
from pathlib import Path
import time

import sympy as sp


def implicit_polynomial(A, tau, k, d, Q, u, X):
    """k = kappa squared, tau = sigma/kappa; return H and P.

    P is a squared Snell relation and H its tilt-square-root norm. They
    are necessary equations; transmitted-branch guards remain mandatory.
    """
    m = sp.Symbol('m')
    R = d - m * (d * tau + Q)
    S = (1 - m * tau) * X - Q
    P = sp.Poly((S + m * R)**2 - k * (tau + m)**2 * (R**2 + S**2), m)
    b = 1 - A**2 * u**2
    v = A * u
    E = P.nth(0) * b**2 + P.nth(2) * v**2 * b + P.nth(4) * v**4
    O = P.nth(1) * v * b + P.nth(3) * v**3
    return sp.expand(E**2 - b * O**2), P


def symbolic_controls():
    A, tau, k, d, Q, u, X, t, m = sp.symbols('A tau k d Q u X t m')
    # Independently derive P by substituting the exact projective position.
    R = d - m * (d * tau + Q)
    S = (1 - m * tau) * X - Q
    Xexact = d * t + Q * (1 - m * t) / (1 - m * tau)
    assert sp.cancel(S.subs(X, Xexact) - R * t) == 0
    P = (S + m * R)**2 - k * (tau + m)**2 * (R**2 + S**2)
    snell_squared = (t + m)**2 - k * (tau + m)**2 * (1 + t**2)
    assert sp.cancel(P.subs(X, Xexact) - R**2 * snell_squared) == 0

    # Norm construction checked without expanding all physical parameters.
    b, v, w = sp.symbols('b v w')
    p = sp.symbols('p0:5')
    E = p[0] * b**2 + p[2] * v**2 * b + p[4] * v**4
    O = p[1] * v * b + p[3] * v**3
    numer = sum(p[j] * v**j * w**(4-j) for j in range(5))
    assert sp.rem(numer - E - w * O, w**2 - b, w) == 0
    assert sp.rem(numer * numer.subs(w, -w) - (E**2 - b * O**2), w**2 - b, w) == 0

    # Only the quadratic-in-X leading part of P is needed for the readout.
    P2 = sp.Poly(sp.expand(P), X).nth(2)
    assert sp.factor(P2 - (1 - m*tau)**2 * (1 - k*(tau+m)**2)) == 0
    h = sp.Symbol('h')
    pc = sp.Poly(P2, m)
    b = 1 - A**2*u**2
    v = A*u
    E2 = pc.nth(0)*b**2 + pc.nth(2)*v**2*b + pc.nth(4)*v**4
    O2 = pc.nth(1)*v*b + pc.nth(3)*v**3
    expected = (1-A**2*(1+tau**2)*u**2)**2 * (
        ((1-k*tau**2)*(1-A**2*u**2)-k*A**2*u**2)**2
        - 4*k**2*tau**2*A**2*u**2*(1-A**2*u**2))
    assert sp.expand(E2**2-b*O2**2-expected) == 0

    a, pbar, qbar, r = sp.symbols('a p q r')
    pp = a * (1+k*(1+h)/(1-h)**2)
    qq = a**2 * (1+2*k*(1+h)/(1-h)**2+k**2/(1-h)**2)
    rr = a*(1+h/k)
    delta = 4*a**2*k**2*h/(1-h)**4
    assert sp.factor(pp**2-qq-delta) == 0
    V = sp.factor(qq-2*pp*a+a**2)
    assert sp.factor(V-a**2*k**2/(1-h)**2) == 0
    rootV = a*k/(1-h)  # a,k>0 and 0<=h<1.
    RofA = a + a**2*delta/(2*V*(pp-a+rootV))
    assert sp.factor(RofA-rr) == 0
    z = (rr-a)*rootV/a**2
    assert sp.factor(z-h/(1-h)) == 0
    quintic = sp.expand(((pbar-a)*a**2 - 2*(r-a)*(qbar-2*pbar*a+a**2))**2
                        - a**4*(qbar-2*pbar*a+a**2))
    assert sp.degree(quintic, a) == 5
    assert sp.factor(quintic.subs({pbar:pp, qbar:qq, r:rr})) == 0
    # Rational repeated-root readout from the reciprocal quartic.
    zz, bb, cc, ee, ff = sp.symbols('z b c e f')
    quartic = zz**4+bb*zz**3+cc*zz**2+ee*zz+ff
    linear_subresultant = sp.subresultants(quartic,sp.diff(quartic,zz),zz)[-2]
    physical = {bb:-2*(r+pbar),cc:r*r+4*r*pbar+qbar,
                ee:-2*r*(qbar+r*pbar),ff:r*r*qbar}
    expected_linear = -8*(pbar*pbar-qbar)*(2*pbar*r-qbar-r*r)**2*(zz-r)
    assert sp.factor(linear_subresultant.subs(physical)-expected_linear) == 0
    assert sp.factor(sp.diff(quartic,zz,2).subs(physical).subs(zz,r)
                     -2*(r*r-2*pbar*r+qbar)) == 0
    # Radicand norm used by the irreducibility proof.
    vv = sp.Symbol('v')
    norm = (1-h)**2+2*a*((1-h)*(h-k)-2*h*k)*vv+a*a*(h+k)**2*vv*vv
    assert sp.factor(sp.discriminant(norm,vv)-16*a*a*h*k*(h+k-1)) == 0
    # Distance and signed incidence from low polynomial coefficients,
    # including normal incidence without dividing by h.
    pm = sp.Poly(P,m)
    first_v = a*(2*pm.nth(0)*pm.nth(2)-4*pm.nth(0)**2-pm.nth(1)**2)
    xx = sp.Symbol('shifted_X')
    shifted = sp.Poly(sp.expand(first_v.subs(X,xx+Q)),xx)
    hh = k*tau**2
    C3 = shifted.nth(3)/(1-hh)**2
    C2 = shifted.nth(2)/(1-hh)**2
    U = (C3*(1-hh)**2/(4*a)+Q*(1-hh)*(1+(1-hh)*tau**2))/(2*k)
    assert sp.factor(U-d*tau) == 0
    G = k*(1+2*hh)+1-3*hh+4*hh**2-2*hh**2*(1-hh)/k
    distance_squared = (-C2*(1-hh)**2/(2*a)-2*Q*d*tau*(hh**2-2*k-1)
                        -Q**2*tau**2*(1-hh)*(1+k-hh))/G
    assert sp.factor(distance_squared-d*d) == 0
    assert sp.factor(C2.subs(tau,0)+2*a*(1+k)*d*d) == 0
    # The finite angular readout used after removing the last prism.
    outp, outz, sigma, kap = sp.symbols('outp outz sigma kap')
    expansion = (outp-sigma)**2+(kap-outz)**2
    target = 1+sigma**2+kap**2-2*sigma*outp-2*kap*outz
    assert sp.rem(sp.expand(expansion-target),outp**2+outz**2-1,outp) == 0
    # Q=0 primitive curve: remove the known content before readout.
    f0 = (1-hh)*X**2-hh*d**2
    f1 = 2*d*X-2*k*tau*(d**2+X**2)
    f2 = (1-k)*d**2-k*X**2
    Fzero = ((f0*(1-a*vv)+f2*a*vv)**2-a*vv*(1-a*vv)*f1**2)/(1-hh)**2
    first_zero = sp.Poly(sp.expand(Fzero),vv).nth(1)
    c0,c1,c2,c3 = [sp.Poly(first_zero,X).nth(i) for i in range(4)]
    pzero = a*(1+k*(1+hh)/(1-hh)**2)
    qzero = a**2*(1+2*k*(1+hh)/(1-hh)**2+k*k/(1-hh)**2)
    assert sp.factor(c1-d*d*c3) == 0
    assert sp.factor(2*pzero*d**4+c2*d*d-c0) == 0
    ezero = sp.Poly(sp.expand(Fzero),vv).nth(2).subs(X,0)/d**4
    assert sp.factor(qzero-ezero-4*a*a*(k-hh)/(1-hh)**2) == 0
    aq = ((1-hh+2*hh**2)*a*a-pzero*(1-hh)**2*a
          +(qzero-ezero)*(1+hh)*(1-hh)**2/4)
    assert sp.factor(aq) == 0
    assert sp.factor(c3*(1-hh)**2/(8*a*d*k)-tau) == 0
    return {'checks': ['projective position identity', 'squared Snell substitution',
                      'tilt elimination norm', 'leading position coefficient',
                      'shape invariants', 'monotone inverse identity', 'quintic identity',
                      'linear subresultant readout', 'radicand norm discriminant',
                      'signed incidence and distance coefficient identities',
                      'normal incidence distance identity', 'simple critical root identity',
                      'finite angular readout identity', 'zero-offset distance quadratic',
                      'zero-offset wedge quadratic', 'zero-offset signed incidence'],
            'all_passed': True,
            'inverse_polynomial_degree': 5,
            'scope': 'Fixed incoming ray; necessary implicit equations, with physical guards separate.'}


def rational_curve_control(normal_incidence=False):
    # One exact rational parameter witness; factoring checks that this
    # instance's polynomial really has degree four over Q(u).
    u, X = sp.symbols('u X')
    R = sp.Rational
    A, d, Q = R(1,5), R(100), R(2)
    sigma, kappa = (R(0), R(3,2)) if normal_incidence else (R(3,13),R(20,13))
    tau, k = sigma/kappa, kappa**2
    H, _ = implicit_polynomial(A,tau,k,d,Q,u,X)
    poly = sp.Poly(H,u,X)
    factors = sp.factor_list(H)[1]
    assert all(i % 2 == 0 for (i,j),c in poly.terms())
    assert poly.degree(u) == 8 and poly.degree(X) == 4
    assert len(factors) == 1 and factors[0][1] == 1
    a = A*A
    h = k*tau*tau
    assert R(169,100) < k+h < R(81,25)

    # Exact physical point with rational tilt cosine and algebraic exit
    # cosine. Its total-reflection/forward/denominator guards are positive.
    s, c = R(40,401), R(399,401)
    q = sigma*c+kappa*s
    exit_cos = sp.sqrt(1-q*q)
    out_sin = q*c-exit_cos*s
    out_cos = q*s+exit_cos*c
    slope = out_sin/out_cos
    m = s/c
    Y = d*slope+Q*(1-m*slope)/(1-m*tau)
    # Reducing rationally before substituting avoids a huge expression.
    point_P = ((1-m*tau)*Y-Q+m*(d-m*(d*tau+Q)))**2 - k*(tau+m)**2*(
        (d-m*(d*tau+Q))**2+((1-m*tau)*Y-Q)**2)
    assert sp.simplify(point_P) == 0
    assert sp.simplify(H.subs({u:s/A,X:Y})) == 0
    # Build 33 exact rational graph points by choosing rational outgoing
    # unit rays. The displayed inverse input is v=u squared, also rational.
    # This is a curve-algebra control, not a test on a moving optical scan.
    vv = sp.Symbol('v')
    Hv = sp.Poly(sum(coef*vv**(i//2)*X**j for (i,j),coef in poly.terms()),vv,X)
    rows = []
    distinct_v = set()
    for i in range(33):
        half_angle = R((1 if normal_incidence else 120)+i,1000)
        out_x = 2*half_angle/(1+half_angle**2)
        out_z = (1-half_angle**2)/(1+half_angle**2)
        mm = (out_x-sigma)/(kappa-out_z)
        vi = mm**2/(a*(1+mm**2))
        yi = d*out_x/out_z+Q*(1-mm*out_x/out_z)/(1-mm*tau)
        assert 0 < vi < 1
        assert out_z-mm*out_x > 0 and 1-mm*tau > 0
        assert d-mm*(d*tau+Q) > 0
        assert Hv.eval({vv:vi,X:yi}) == 0
        assert vi not in distinct_v
        distinct_v.add(vi)
        rows.append([vi**ii*yi**jj for ii in range(5) for jj in range(5)])
    prime = 1000000007
    modrows = []
    for row in rows:
        converted = []
        for value in row:
            numerator, denominator = value.as_numer_denom()
            assert int(denominator) % prime != 0
            converted.append(int(numerator)%prime*pow(int(denominator)%prime,-1,prime)%prime)
        modrows.append(converted)
    rank = 0
    for column in range(25):
        pivot = next((i for i in range(rank,33) if modrows[i][column]),None)
        if pivot is None:
            continue
        modrows[rank],modrows[pivot] = modrows[pivot],modrows[rank]
        inv = pow(modrows[rank][column],-1,prime)
        modrows[rank] = [(x*inv)%prime for x in modrows[rank]]
        for i in range(rank+1,33):
            c = modrows[i][column]
            modrows[i] = [(x-c*y)%prime for x,y in zip(modrows[i],modrows[rank])]
        rank += 1
    assert rank == 24
    # Modular rank is an exact lower bound over Q; the nonzero exact H
    # relation supplies the matching upper bound.
    return {'parameter_witness': {'A':str(A),'tau':str(tau),'kappa_squared':str(k),
                                  'd':str(d),'Q':str(Q)},
            'bidegree': [poly.degree(u),poly.degree(X)], 'nonzero_monomials':len(poly.terms()),
            'irreducible_over_rationals':True, 'exact_physical_point_passed':True,
            'rational_graph_points':33, 'exact_interpolation_rank':rank,
            'rank_certificate_prime':prime,
            'claim_limit':'One algebraic control; not a universal minimality or interpolation-rank proof.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    out = {'symbolic': symbolic_controls(), 'rational_curve':rational_curve_control(),
           'normal_incidence_curve':rational_curve_control(normal_incidence=True),
           'elapsed_seconds':time.perf_counter()-started}
    payload = json.dumps(out,indent=2)
    print(payload)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(payload+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
