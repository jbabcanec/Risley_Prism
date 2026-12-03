"""Target F (upstream prism, P = 2): exact symbolic checks of every identity
used in paper/P2_THEORY_2026_09_28/F_upstream_lipschitz.md.

sympy only. No optical model is run, no parameters are fitted. Each check is
an algebraic or trigonometric identity in free symbols; the script asserts
that the difference simplifies to 0 (or that a stated sign holds as an
identity). Run from the repo root: python experiments/p2_theory_2026_09_28/F_identities.py
"""
import sympy as sp

R = dict(real=True)
x, y, X, D, psi, al, n, a, w, tau, tp, tm, t0 = sp.symbols(
    'x y X D psi alpha n a w tau t_p t_m t_0', **R)
A, u, B, vp, vm, bp, bm = sp.symbols('A u B v_p v_m b_p b_m', positive=True)


def zero(name, expr, how=sp.simplify):
    r = how(expr)
    if r != 0:
        r = sp.simplify(sp.expand_trig(r))
    assert r == 0, (name, r)
    print(f'{name}: OK')


# F1. Symmetric-pair identities (Lemma F1).
# c_p = X + D, c_m = X - D (exit angles to the face normal at tilts +psi, -psi)
cp, cm = X + D, X - D
zero('F1a sum-to-product', sp.expand_trig(sp.sin(X) * sp.cos(D) - (sp.sin(cp) + sp.sin(cm)) / 2))
zero('F1b sum-to-product', sp.expand_trig(sp.cos(X) * sp.sin(D) - (sp.sin(cp) - sp.sin(cm)) / 2))
# with sin c_pm = n sin(alpha +- psi):
zero('F1c half-sum = a cos psi', sp.expand_trig(n * (sp.sin(al + psi) + sp.sin(al - psi)) / 2
                                               - n * sp.sin(al) * sp.cos(psi)))
zero('F1d half-diff = B sin psi', sp.expand_trig(n * (sp.sin(al + psi) - sp.sin(al - psi)) / 2
                                                - n * sp.cos(al) * sp.sin(psi)))
# theta_+ = c_p - psi, theta_- = c_m + psi  =>  x = X, psi + y = D
thp, thm = cp - psi, cm + psi
zero('F1e x = X', (thp + thm) / 2 - X)
zero('F1f psi + y = D', psi + (thp - thm) / 2 - D)

# F2. Inverse formulas (Theorem F2): tan psi and B from (I1'), (I2').
a_of = sp.sin(x) * sp.cos(psi + y) / sp.cos(psi)          # (I1') solved for a
zero('F2a tan psi', (sp.sin(x) * sp.cos(y) - a_of) / (sp.sin(x) * sp.sin(y)) - sp.tan(psi),
     how=lambda e: sp.simplify(sp.expand_trig(e)))
B_of = sp.cos(x) * sp.sin(psi + y) / sp.sin(psi)          # (I2') solved for B
zero('F2b B', B_of - (sp.cos(x) * sp.cos(y) + sp.cos(x) * sp.sin(y) / sp.tan(psi)),
     how=lambda e: sp.simplify(sp.expand_trig(e)))
# odd part of b and even part of v in angle form
zero('F2c b_o = cos x sin y', sp.expand_trig(sp.cos(x) * sp.sin(y) - (sp.sin(x + y) - sp.sin(x - y)) / 2))
zero('F2d v_e = cos x cos y', sp.expand_trig(sp.cos(x) * sp.cos(y) - (sp.cos(x + y) + sp.cos(x - y)) / 2))
# gradient norms <= 1:  1 - |grad|^2 is a sum of squares
g1 = sp.cos(x)**2 * sp.cos(y)**2 + sp.sin(x)**2 * sp.sin(y)**2      # |grad sin x cos y|^2
g2 = sp.cos(x)**2 * sp.sin(y)**2 + sp.sin(x)**2 * sp.cos(y)**2      # |grad sin x sin y|^2
zero('F2e 1 - g1 = g2', sp.expand(sp.expand_trig(1 - g1 - g2).subs(sp.cos(x)**2, 1 - sp.sin(x)**2)
                                   .subs(sp.cos(y)**2, 1 - sp.sin(y)**2)))
# the same pair relation read as face-from-two-rays with faces +w, -w:
bpp = a + w * (B - vp)
bmm = a - w * (B - vm)
zero('F2f face-from-two-rays pair', B * (bpp + bmm - 2 * a) - ((bpp - a) * vm + (bmm - a) * vp))

# F3. The derivative of theta_out in the face tilt and its monotonicity.
chi = sp.symbols('chi', real=True)
Phi = n * sp.cos(chi) / sp.sqrt(1 - n**2 * sp.sin(chi)**2)
zero('F3a dPhi/dchi', sp.diff(Phi, chi) - n * (n**2 - 1) * sp.sin(chi) / (1 - n**2 * sp.sin(chi)**2)**sp.Rational(3, 2))
# (Phi)^2 - 1 = (n^2 - 1)/(1 - n^2 sin^2 chi) >= n^2 - 1 on the branch -> Phi >= n
zero('F3b Phi^2 - 1', sp.simplify(Phi**2 - 1 - (n**2 - 1) / (1 - n**2 * sp.sin(chi)**2)
                                   ).subs(sp.cos(chi)**2, 1 - sp.sin(chi)**2))
# B - cos(theta_0) = (n^2 - 1)/(B + cos theta_0)
s0 = sp.symbols('s0', real=True)
Bt, c0 = sp.sqrt(n**2 - s0**2), sp.sqrt(1 - s0**2)
zero('F3c B - cos th0', sp.simplify((Bt - c0) * (Bt + c0) - (n**2 - 1)))

# F4. The incidence-free equation h(A) (Theorem F3).
Cu = sp.sqrt(1 - A**2 * u**2) / (A * u)                           # cot(arcsin(A u))
zero('F4a dcot/dA', sp.diff(Cu, A) + 1 / (A**2 * u * sp.sqrt(1 - A**2 * u**2)))
# 1/sqrt(1-X) - 1/sqrt(1-Y) >= (X-Y)/2 : derivative of (1-t)^(-1/2) is (1/2)(1-t)^(-3/2) >= 1/2
tt = sp.symbols('t', real=True)
zero('F4b d/dt (1-t)^(-1/2)', sp.diff((1 - tt)**sp.Rational(-1, 2), tt) - sp.Rational(1, 2) * (1 - tt)**sp.Rational(-3, 2))
# a = 0 closed form: e_u^2/u^2 = A^2 (n^2 + 1 - 2 n k_u)  when B = n, cos^2 x = 1,
# from (B - k)^2 = e^2 cot^2 psi and e^2 + k^2 = 1:
e, k = sp.symbols('e k', real=True)
zero('F4c normal-incidence linear form',
     sp.expand((e**2 / u**2) - A**2 * (n**2 + 1 - 2 * n * k)
               - (e**2 / u**2 - A**2 * ((n - k)**2 + e**2))).subs(e**2, 1 - k**2))

# F5. Position step (Theorem F4).
Mp = (1 - w * tp) / (1 - w * tau)
Mm = (1 + w * tm) / (1 + w * tau)
S = tp + tm - 2 * tau
Dt = tp - tm
zero('F5a M_- - M_+', sp.simplify(Mm - Mp - w * (S + w * tau * Dt) / (1 - w**2 * tau**2)))
Eg = Dt - (Mp - Mm) * t0
zero('F5b E_g', sp.simplify(Eg - (Dt + w * t0 * (S + w * tau * Dt) / (1 - w**2 * tau**2))))
dM = Mp - Mm
zero('F5c dDM/dw', sp.simplify(sp.diff(dM, w) + (tp - tau) / (1 - w * tau)**2 + (tm - tau) / (1 + w * tau)**2))
zero('F5d dDM/dt+', sp.simplify(sp.diff(dM, tp) + w / (1 - w * tau)))
zero('F5e dDM/dt-', sp.simplify(sp.diff(dM, tm) + w / (1 + w * tau)))
zero('F5f dDM/dtau', sp.simplify(sp.diff(dM, tau) - (w * Mp / (1 - w * tau) + w * Mm / (1 + w * tau))))
pp, pm = (1 - w * tau)**-2, (1 + w * tau)**-2
zero('F5g p+ - p-', sp.simplify(pp - pm - 4 * w * tau / (1 - w**2 * tau**2)**2))
zero('F5h split of dDM/dw', sp.simplify(((tp - tau) * pp + (tm - tau) * pm) - (S * (pp + pm) / 2 + Dt * (pp - pm) / 2)))
# tan x + tan y - 2 tan((x+y)/2) = sin(x+y) (1 - cos(x-y)) / (2 cos x cos y cos^2((x+y)/2))
P_, Q_ = sp.symbols('P Q', real=True)      # x = P + Q, y = P - Q
lhs = (sp.tan(P_ + Q_) + sp.tan(P_ - Q_) - 2 * sp.tan(P_)
       - sp.sin(2 * P_) * (1 - sp.cos(2 * Q_)) / (2 * sp.cos(P_ + Q_) * sp.cos(P_ - Q_) * sp.cos(P_)**2))
zero('F5i tan convexity', sp.simplify(sp.expand_trig(lhs.rewrite(sp.cos)).rewrite(sp.sin)))
# three-line concurrency: exit ray through (y_u, 9+g) slope t, internal line Q1 + tau (z-9),
# exit face z - 9 = m * lateral  =>  (y_u - g t)(1 - m tau) = Q1 (1 - m t)
yu, g, Q1, m, t, z = sp.symbols('y_u g Q1 m t z', real=True)
zE = sp.solve(sp.Eq(Q1 + tau * (z - 9), yu + t * (z - 9 - g)), z)[0]
latE = Q1 + tau * (zE - 9)
zero('F5j transfer from concurrency', sp.simplify(((zE - 9) - m * latE) * (tau - t)
                                                   - ((yu - g * t) * (1 - m * tau) - Q1 * (1 - m * t))))

# F6. Conversions.
th = sp.symbols('theta', real=True)
tau2 = sp.sin(th) / sp.sqrt(n**2 - sp.sin(th)**2)
zero('F6a dtau2/dtheta', sp.simplify(sp.diff(tau2, th) - n**2 * sp.cos(th) / (n**2 - sp.sin(th)**2)**sp.Rational(3, 2)))
zero('F6b dtau2/dn', sp.simplify(sp.diff(tau2, n) + n * sp.sin(th) / (n**2 - sp.sin(th)**2)**sp.Rational(3, 2)))
sv = sp.symbols('s', positive=True)
d1 = sp.diff(n**2 / (n**2 - sv**2)**sp.Rational(3, 2), n)
zero('F6c n-monotone (1)', sp.simplify(d1 + n * (n**2 + 2 * sv**2) / (n**2 - sv**2)**sp.Rational(5, 2)))
d2 = sp.diff(n * sv / (n**2 - sv**2)**sp.Rational(3, 2), n)
zero('F6d n-monotone (2)', sp.simplify(d2 + sv * (2 * n**2 + sv**2) / (n**2 - sv**2)**sp.Rational(5, 2)))
zero('F6e dA/dw', sp.simplify(sp.diff(w / sp.sqrt(1 + w**2), w) - (1 + w**2)**sp.Rational(-3, 2)))
zero('F6f dw/dA', sp.simplify(sp.diff(A / sp.sqrt(1 - A**2), A) - (1 - A**2)**sp.Rational(-3, 2)))
rho = sp.symbols('rho', positive=True)
zero('F6g d cot/d rho', sp.simplify(sp.diff(sp.sqrt(rho**2 - 1), rho) - rho / sp.sqrt(rho**2 - 1)))
print('all F identities verified')
