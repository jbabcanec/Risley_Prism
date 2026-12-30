"""Symbolic upstream elimination for Y's coupled-jet inverse.

No optical samples, fits, or solver experiments. The input symbols are
unrelated exact indeterminates. Global admissible uniqueness is inherited
from Y; this verifies the new elimination identities and polynomial degree.
"""
import sympy as sp


def main():
    u, v, T = sp.symbols("u v T")
    c, h, ell, R, W = sp.symbols("c h ell R W")
    a3, b3 = sp.symbols("a3 b3")
    H = 1 + T**2
    F = (1-u)/u
    e1 = H*F
    e2 = H*T*F*(3*F+2)/2
    e3 = F*H*(F**2+F+1+(5*F**2+7*F+2)*T**2)/2
    lam1 = -F*T/(F+1)
    lam3 = -F*T*((F+1)**2*(3*F**2+5*F+5)
             +T**2*(3*F**4+11*F**3+17*F**2+13*F+6))/(2*(F+1)**3)
    Nb = u + T**2*(3+u-2*u**2)-T**4*(1-u)**2
    J = T**2*u**4+H*u**2+T**2*u+1-T**2
    assert sp.factor(2*e3/e1**3-1-Nb/(H**2*(1-u)**2)) == 0
    assert sp.factor(2*(lam3-lam1*e3/e1)/e1**3
                     +2*T*u*J/(H**3*(1-u)**2)) == 0
    assert sp.factor(6*e2/e1**2-3*T*(3-u)/(H*(1-u))) == 0

    D = H+T**2*v
    G = H*h+T*v*c
    E = H*(c-2*T*h)-(c*T**2+3*T*H)*v-3*T**3*v**2
    A = T*E
    B = H*ell*D-2*H*G-3*(v+T**2*v**3)*D
    g = G/D
    Q1 = c-2*g*T-3*T*v
    assert sp.factor(Q1-E/D) == 0
    assert sp.factor(g-T*v*(c-g*T)/H-h) == 0
    assert sp.factor((A*u+B)/D
                     -(H*(ell-2*g)-3*(v+T**2*v**3)+T*u*Q1)) == 0

    n2 = (1+T**2*v**2)/(H*v**2)
    alpha = -3*T*v*(1-v**2)*(1+T**2*v**2)+a3
    beta = (-3*H*v*(1-v**2)*(1+T**2*v**2)
            +15*T**2*v*(1-v**2)**2*(1+T**2*v**2)+b3)
    assert sp.factor((alpha-a3)/H**2+3*n2*(n2-1)*T*v**5) == 0
    assert sp.factor((beta-b3)/H**3
        -(-3*n2*(n2-1)*v**5+15*n2*(n2-1)**2*T**2*v**7)) == 0
    L = (R*H*Nb+3*T*(3-u)*(1-u)*alpha
         +(1-u)**2*(beta-R*H**3*W))
    Q = D*L-2*A*u*J
    forward_W = (2*e3/e1**3-1
        +(Q1*2*(lam3-lam1*e3/e1)/e1**3
          +6*alpha/H**2*e2/e1**2+beta/H**3)/R)
    assert sp.factor(Q-R*H**3*(1-u)**2*D*(forward_W-W)) == 0

    # Verify denominator clearing with unrelated A,B to avoid huge expressions.
    aa, bb = sp.symbols("aa bb")
    Nb_h = ((3*T**2-T**4)*aa**2
            -(1+T**2+2*T**4)*aa*bb-(2*T**2+T**4)*bb**2)
    L_h = (R*H*Nb_h+3*T*(3*aa+bb)*(aa+bb)*alpha
           +(aa+bb)**2*(beta-R*H**3*W))
    P = (D*aa**2*L_h+2*bb*(T**2*bb**4+H*bb**2*aa**2
             -T**2*bb*aa**3+(1-T**2)*aa**4))
    Q_free = D*L-2*aa*u*J
    assert sp.factor(P-aa**4*Q_free.subs(u, -bb/aa)) == 0
    assert sp.factor(L.subs(u, 1)-R*H*(1+2*T**2)) == 0

    # Degree 20: only D*A^2*B^2*beta and 2*T^2*B^5 reach it.
    assert sp.degree(A, v) == 2 and sp.degree(B, v) == 4
    assert sp.degree(D, v) == 1 and sp.degree(alpha, v) == 5
    assert sp.degree(beta, v) == 7
    lead = (sp.Poly(D, v).LC()*sp.Poly(A, v).LC()**2
            *sp.Poly(B, v).LC()**2*sp.Poly(beta, v).LC()
            +2*T**2*sp.Poly(B, v).LC()**5)
    assert sp.factor(lead-729*T**22) == 0

    # At normal incidence geometry is explicit and the first glass is quadratic.
    assert sp.factor(g.subs(T, 0)-h) == 0
    assert sp.factor((A*u+B).subs(T, 0)-(ell-2*h-3*v)) == 0
    normal_W = forward_W.subs({T: 0, a3: 0})
    assert sp.factor(normal_W-(u/(1-u)**2+(3*(v**3-v)+b3)/R)) == 0
    print("PROVED: symbolic identities; regular degree 20, leading 729*T^22;")
    print("exceptional quadratic branches; normal explicit geometry and quadratic glass.")
    print("Scope: exact upstream normalized jets and recovered context; not raw samples.")


if __name__ == "__main__":
    main()
