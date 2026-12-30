"""Symbolic cross-checks for the written rank proof, using SymPy 1.14.

This checks rational identities, not branch accessibility, nonzero
denominators, analytic continuation or limiting arguments.
"""
from sympy import I, cancel, expand, fraction, symbols

results = []


def check(name, lhs, rhs):
    if expand(fraction(cancel(lhs - rhs))[0]) != 0:
        raise ArithmeticError(name)
    results.append(name)


def main():
    results.clear()
    G, d, K, s, t, a, x, y, h, q, r, b, X = symbols("G d K s t a x y h q r b X", real=True)
    T = d + 3
    M, N = 3+G+K, G-3-K
    B, C, L = K-G, 6+G+K, 6+2*G
    # Distinct.md, including the occurrence of the constants 3 and 6.
    check("exit plane minus component", -2*K-6+M, N)
    check("large product", (-T-b)*(T-b-6), (3+b)**2-d**2)
    check("axial small positive", -(M+T)*(N+T), -(C+d)*(d-B))
    check("axial small negative", -(M-T)*(N-T), (K+G-d)*(6+B+d))
    # FreeMiddle.md. The involution preserves both screen coordinates.
    b2 = -b*(X-d)/(X+d)
    check("middle plus", (X+d)/b, (-X+d)/b2)
    check("middle minus", (X-d)*b, (-X-d)*b2)
    check("first grazing condition", (1+r*r)*h*h-2*h*(h-(1-q*q-r*r*h*h)/(2*h))
          + h*h+q*q-1, 0)
    # FreeFirstTilt.md, norm of the coefficient of x under the reflection.
    nu, mu = (s-t)/2, (s+t)/2
    for sign in (-1, 1):
        den = s*t-1+2*sign*nu
        check(f"reflection {sign}", (1-2*mu**2/den)**2 -
              (2*mu*(sign-nu)/den)**2, 1)
    # LockedAxial.md. Large third kick on the positive glass sheet.
    B0 = 3+G*nu-(3+K)*mu
    correction = 2*(T*(1-nu)-B0)/((s-1)*(1+t))
    plus = -M-T + correction*(s-1)
    minus = N+T + correction*(1+t)
    check("large plus", plus, (d-C-(d-B)*s)/(1+t))
    check("large minus", minus, (d+B+(d+C)*t)/(s-1))
    check("factored product", plus*minus, -(d-B-L/(1-s))*(d+B+L*t/(1+t)))
    # Clear both denominators before extracting the imaginary part.
    z, tz = x+I*y, a*(x-I*y)
    delta = a*(x*x+y*y)
    numerator = -((d-B)*(1-z)-L)*((d+B)*(1+tz)+L*tz)*(1-z.conjugate())*(1+tz.conjugate())
    bracket = ((d+B)*(1+a*delta)+(d-B)*(a+delta)+L*a*(delta-1)+(4*B+2*L)*a*x)
    check("imaginary part", (numerator-numerator.conjugate())/(2*I), L*y*bracket)
    check("exceptional ratio", B0.subs(t, s-2)/(1-s), 3+K-(3+G)/(s-1))
    check("exceptional product imaginary coefficient", C+B, 2*(3+K))
    # Nonvanishing.md. Write q_e=l, q_t=u. The new axial coordinate is h-k.
    l, u, k = symbols("l u k", real=True)
    z = h-k
    S = z-r*(l+r*k)
    check("source Q dot T", u+(l+r*k)*r*u/S, z*u/S)
    check("source B dot T", u/h+(l/h+r)*r*u/S, (1+r*r)*z*u/(h*S))
    check("transfer denominator", S+r*k*(l/h+r), z*(1-r*l/h))
    print(f"PASS  {len(results)} exact symbolic identities")
    for result in results:
        print(" ", result)


if __name__ == "__main__":
    main()
