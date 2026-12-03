"""Exact algebra for ordinary-phase, two-screen angular calibration.

Symbols are unrelated indeterminates. No optical samples or solver trials.
"""
import sympy as sp
from fractions import Fraction as Q


def main():
    a, b1, b2, B, U, p1, p2, v1, v2 = sp.symbols(
        "a b1 b2 B U p1 p2 v1 v2")
    equations = [p1*U-B**2-1-a**2+2*a*b1+2*B*v1,
                 p2*U-B**2-1-a**2+2*a*b2+2*B*v2]
    polynomial = ((p1-p2)*B**2-2*(p1*v2-p2*v1)*B
                  +(p1-p2)*(1+a**2)-2*a*(p1*b2-p2*b1))
    assert sp.expand(p2*equations[0]-p1*equations[1]-polynomial) == 0

    # Unsquared face identity gives the squared affine equation exactly.
    u, A, b, v = sp.symbols("u A b v")
    face_squared = (b-a)**2*(1-A**2*u**2)-A**2*u**2*(B-v)**2
    normalized = (b-a)**2/(A**2*u**2)-B**2-1-a**2+2*a*b+2*B*v
    assert sp.factor(sp.expand(face_squared/(A**2*u**2)-normalized)
                     .subs(v**2, 1-b**2)) == 0

    # Opposite phases, retained in unsquared form.
    bp, bm, vp, vm, k = sp.symbols("bp bm vp vm k")
    eqp, eqm = bp-a-k*(B-vp), bm-a+k*(B-vm)
    assert sp.expand(eqp+eqm-(bp+bm-2*a-k*(vm-vp))) == 0

    # Normal incidence: the reciprocal-index ambiguity has explicit roots.
    n, M = sp.symbols("n M", positive=True)
    ratio = (n**2+1)/(2*n)
    assert sp.factor(n**2-2*ratio*n+1) == 0
    assert sp.factor((1/n)**2-2*ratio/n+1) == 0
    assert sp.factor((A**2*(n**2+1))/(2*A**2*n)-ratio) == 0
    # Exact budget checks for the finite-input diameter proof.
    eta, separation = Q(1, 10**8), Q(50)
    delta = 4*eta/separation
    amin, amax = Q(1, 10), Q(31, 100)
    qmin, qmax = Q(29, 100), Q(42, 100)
    cp = Q(23, 50)
    assert qmax/Q(95, 100) < Q(9, 20)
    assert Q(21, 1000)+Q(9, 20)*amax < Q(18, 100)
    assert Q(18, 100)**2+Q(98, 100)**2 < 1
    assert qmax**2+(cp*amax)**2 < Q(1, 5)
    assert 2*qmax*Q(21, 1000)/Q(98, 100) == Q(18, 1000)
    assert 2*Q(7, 5)*cp/Q(98, 100) < Q(132, 100)
    # Sum of three absolute data derivatives of the quadratic.
    data_gradient_over_h = (Q(138, 125)+Q(4761, 625000)*amax
                           +Q(11109, 15625)*amax**2)
    assert data_gradient_over_h < Q(6, 5)
    gap_coefficient = Q(3, 4)*qmin**2
    global_slope = Q(18, 100)*gap_coefficient
    coarse = Q(6, 5)*delta/(global_slope*amin**3)
    assert coarse < Q(1, 10000)
    local_slope = Q(3, 2)*qmin**3*Q(899, 900)
    assert local_slope > Q(73, 2000)
    assert Q(6, 5)/Q(73, 2000) < 33
    Berror = 33*delta/amin**3
    assert Berror+delta < Q(27, 10**6)
    assert Q(27, 10**6)+2*delta < qmin/Q(10000)
    assert (1+Q(1, 10**7))/Q(9999, 10000) < Q(1001, 1000)
    assert Q(1001, 1000)/qmin < Q(7, 2)
    assert 1/qmin+Q(7, 2)*amax*Q(18, 100)/Q(98, 100) < 4
    assert 1/qmin < 4
    assert 180/(Q(314, 100)*Q(95, 100)) < 61
    Aerror = 8*delta+Q(231, 2)*delta/amin**2
    assert 61*Aerror < Q(565, 10**6)
    assert Berror+delta/50 < Q(26401, 10**9)
    print("PROVED: unsquared-face elimination, non-expanded quadratic identity,")
    print("opposite-phase identity and reciprocal normal-index roots.")
    print("PROVED rational budget: eta=1e-8, screen separation50, wedgefloor.1;")
    print("compatible-glass diameter<.000026401, wedge-angle diameter<.000565 deg.")
    print("Scope: controlled phase states and two screen positions; no raw-scan theorem.")


if __name__ == "__main__":
    main()
