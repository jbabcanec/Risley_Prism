"""Target C: exact symbolic checks of the identities used in
paper/P2_THEORY_2026_09_28/C_analyticity_tail.md. Sympy only; no optics runs.

Square roots are treated as symbols K = sqrt(1 - a^2/n^2), Cp = sqrt(1 - s^2),
R = sqrt(w), w = 1 - n^2 u^2, and identities are proved by reducing numerators
modulo the Groebner basis {R^2 - w, K^2 - (1 - a^2/n^2), Cp^2 - (1 - s^2)}
(lex R > K > Cp; pairwise coprime leading monomials, so it is a Groebner
basis). A zero normal form proves the identity on the branch variety.
"""
import sympy as sp

a, s, n, p, G, x, y = sp.symbols('a s n p G x y', real=True)
q, Kk = sp.symbols('q Kmax', positive=True)
K, Cp, R = sp.symbols('K Cp R')

al = a / n
u = al * Cp + s * K                  # sin(a' + phi)
w = 1 - n**2 * u**2
b = n * u * Cp - R * s               # sin(theta_out)
v = R * Cp + n * u * s               # cos(theta_out)
D = Cp * K - s * al                  # cos(a' + phi)
rels = [R**2 - w, K**2 - (1 - a**2 / n**2), Cp**2 - (1 - s**2)]


def zero(expr, label):
    num = sp.numer(sp.together(sp.expand(expr)))
    num = sp.expand(num * n**12)
    _, r = sp.reduced(num, [sp.expand(e * n**2) for e in rels], R, K, Cp,
                      order='lex', domain=sp.QQ.frac_field(a, s, n, p, G))
    ok = sp.simplify(r) == 0
    print(('OK  ' if ok else 'FAIL'), label)
    assert ok
    return ok


# 1. Vector Snell of fmodel._trace_axis reproduces (alpha, K) at the entry
#    face and (b, v) at the exit face; the three unit relations.
cy_exit = -Cp * al - s * K           # -(cos phi) sin a' - (sin phi) cos a'
zero(cy_exit + u, 'exit cy = -u')
zero(1 - (n * cy_exit)**2 - w, 'fmodel tir quantity = w')
zero(n * (-Cp) * cy_exit - s * R - b, 'fmodel sf0 = b')
zero(-(n * s * cy_exit) + Cp * R - v, 'fmodel sf2 = v')
zero(b**2 + v**2 - 1, 'b^2 + v^2 = 1')
zero(D**2 + u**2 - 1, 'D^2 + u^2 = 1')
zero(Cp * v - s * b - R, 'cos(phi) v - s b = sqrt(w)  (= cos c)')

# 2. Graze quantity at the exit face: 1 - m tan a' = D / (Cp K).
m_sl, ta, tt = s / Cp, al / K, b / v
zero((1 - m_sl * ta) - D / (Cp * K), "graze: 1 - m tan a' = D/(cos phi K)")

# 3. Position transfer: fmodel's two intersections equal the closed form.
p_exit = (p + 3 * ta) / (1 - m_sl * ta)
p_next = p_exit + (G - m_sl * p_exit) * tt
zero(p_next - ((K * p + 3 * al) * R / (D * v) + G * b / v),
     'p_next = (K p + 3 alpha) sqrt(w)/(D v) + G b/v')

# 4. Derivative formulas (implicit differentiation of the roots).
def d(expr, var):
    dK = -a / (n**2 * K) if var == a else 0
    dC = -s / Cp if var == s else 0
    du = sp.diff(u, var) + sp.diff(u, K) * dK + sp.diff(u, Cp) * dC
    dR = -n**2 * u * du / R
    return (sp.diff(expr, var) + sp.diff(expr, K) * dK + sp.diff(expr, Cp) * dC
            + sp.diff(expr, R) * dR)


zero(d(u, a) - D / (n * K), 'du/da = D/(n K)')
zero(d(u, s) - D / Cp, 'du/ds = D/cos(phi)')
zero(d(b, a) - v * D / (K * R), 'db/da = v D/(K sqrt w)')
zero(d(b, s) - v * (n * D - R) / (Cp * R), 'db/ds = v (n D - sqrt w)/(cos(phi) sqrt w)')
tau = b / v
zero(d(tau, a) - d(b, a) / v**3, 'dtau/da = (db/da)/v^3')
zero(d(tau, s) - d(b, s) / v**3, 'dtau/ds = (db/ds)/v^3')
t_in = al / K
zero(d(t_in, a) - 1 / (n * K**3), "d tan a'/da = 1/(n K^3)")
Mg = K * R / (D * v)
for var in (a, s):
    dl = (-(al / (n * K**2)) * (1 if var == a else 0)
          + (u / D**2 - n**2 * u / w) * d(u, var) + (b / v**2) * d(b, var))
    zero(d(Mg, var) - Mg * dl, 'dMg/d%s = Mg (log-derivative formula)' % var)

# 5. |cos(x + i y)|^2 = cos^2 x + sinh^2 y and |sin(x + iy)|^2 = sin^2 x + sinh^2 y.
cz = sp.cos(x + sp.I * y)
sz = sp.sin(x + sp.I * y)
e1 = sp.simplify(sp.expand_complex(cz * sp.conjugate(cz)) - sp.cos(x)**2 - sp.sinh(y)**2)
e2 = sp.simplify(sp.expand_complex(sz * sp.conjugate(sz)) - sp.sin(x)**2 - sp.sinh(y)**2)
print('OK  ' if e1 == 0 and e2 == 0 else 'FAIL', '|cos(x+iy)|^2, |sin(x+iy)|^2')
assert e1 == 0 and e2 == 0

# 6. Lattice shell counts and closed-form tails.
gf = {P: sp.series(((1 + q) / (1 - q))**P, q, 0, 14).removeO() for P in (2, 3)}
k = sp.symbols('k', integer=True, positive=True)
NP = {2: 4 * k, 3: 4 * k**2 + 2}
for P in (2, 3):
    assert all(gf[P].coeff(q, kk) == NP[P].subs(k, kk) for kk in range(1, 14))
    assert gf[P].coeff(q, 0) == 1
print('OK   shell counts N_2(k) = 4k, N_3(k) = 4k^2 + 2 (k = 1..13) and gf ((1+q)/(1-q))^P')
T2 = 4 * q**(Kk + 1) * ((Kk + 1) - Kk * q) / (1 - q)**2
T3 = (4 * q**(Kk + 1) * ((Kk + 1)**2 - (2 * Kk**2 + 2 * Kk - 1) * q + Kk**2 * q**2)
      / (1 - q)**3 + 2 * q**(Kk + 1) / (1 - q))
# telescoping: T(K) - T(K+1) = N(K+1) q^(K+1); T(K) -> 0 as K -> oo for 0<q<1
for P, T in ((2, T2), (3, T3)):
    diff = (T - T.subs(Kk, Kk + 1) - NP[P].subs(k, Kk + 1) * q**(Kk + 1)) / q**(Kk + 1)
    assert sp.simplify(sp.powsimp(sp.expand(diff), force=True)) == 0
    assert sp.limit(T.subs(q, sp.Rational(1, 2)), Kk, sp.oo) == 0
print('OK   tail closed forms T_2, T_3 (telescoping identity, limit 0)')
