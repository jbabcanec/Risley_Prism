"""H_07: exact checks used in Propositions H5 and H6 of the note.
(1) sigma = 0 Taylor coefficients: t = (n-1) s + c3 s^3 + O(s^5),
    c3 = (n-1)(n^2-n+1)/2 ; l = 1 - (n-1) s^2 + O(s^4).
(2) with b = a + phi, sin c = n sin b, theta = c - phi, F = sin(theta) cos(b)/cos(c):
    dF/dphi = [n cos(b)^2 cos(phi)/cos(c)^2 - cos(theta - b)]/cos(c).
(3) t/l = sin(theta) cos(b)/(cos(c) cos(a)) (general incidence), with
    t = tan(theta), l = (1 - m t)/(1 - m tau), m = tan(phi), tau = tan(a).
"""
import sympy as sp
s, n, phi, a = sp.symbols('s n phi a', real=True)
t = s * (n * sp.sqrt(1 - n**2 * s**2) - sp.sqrt(1 - s**2)) / (1 - (n**2 + 1) * s**2)
m = s / sp.sqrt(1 - s**2)
l = 1 - m * t
st = sp.series(t, s, 0, 6).removeO(); sl = sp.series(l, s, 0, 5).removeO()
print("(1) t coefficients s, s^3:", sp.factor(st.coeff(s, 1)), ",", sp.factor(st.coeff(s, 3)))
print("    l coefficients 1, s^2, s^4:", sp.factor(sl.coeff(s, 0)), ",", sp.factor(sl.coeff(s, 2)), ",", sp.factor(sl.coeff(s, 4)))
b = a + phi
c = sp.asin(n * sp.sin(b))
theta = c - phi
F = sp.sin(theta) * sp.cos(b) / sp.cos(c)
claim = (n * sp.cos(b)**2 * sp.cos(phi) / sp.cos(c)**2 - sp.cos(theta - b)) / sp.cos(c)
diff = sp.diff(F, phi) - claim
vals = [sp.N(diff.subs({n: nv, a: av, phi: pv}), 30) for nv, av, pv in [(sp.Rational(13, 10), sp.Rational(1, 5), sp.Rational(1, 7)), (sp.Rational(17, 10), -sp.Rational(1, 3), sp.Rational(1, 4)), (sp.Rational(3, 2), sp.Rational(2, 7), -sp.Rational(3, 10))]]
print("(2) dF/dphi - claim at three rational points (30 digits):", vals)
diffs = sp.simplify(sp.expand_trig(sp.diff(F, phi) - claim).rewrite(sp.cos))
print("    symbolic simplification of the difference:", sp.simplify(diffs))
tt = sp.tan(theta); ll = (1 - sp.tan(phi) * tt) / (1 - sp.tan(phi) * sp.tan(a))
d3 = [sp.N((tt / ll - sp.sin(theta) * sp.cos(b) / (sp.cos(c) * sp.cos(a))).subs({n: nv, a: av, phi: pv}), 30) for nv, av, pv in [(sp.Rational(13, 10), sp.Rational(1, 5), sp.Rational(1, 7)), (sp.Rational(17, 10), -sp.Rational(1, 3), sp.Rational(1, 4))]]
print("(3) t/l - sin(theta)cos(b)/(cos(c)cos(a)) at two points:", d3)
