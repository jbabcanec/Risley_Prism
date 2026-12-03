"""H_01: exact closed form of the one-prism response in the tilt slope m.

Claim (Theorem H1 of H_algebraic_fourier.md): with
    w = sigma + kappa m,  g = 1 + m^2 - w^2,  N = 1 - m tau,  R = d N - Q m,
    tau = sigma/kappa, kappa^2 = n^2 - sigma^2,
the one-axis position is
    X = ( Q g - d m N + w R sqrt(g) ) / ( (1 - w^2) N ).
Checks performed here, all exact (sympy) or at 60 digits on an exact rational
instance (mpmath) as a control of the algebra:
 (1) tan(theta_out) = (w sqrt(g) - m)/(1 - w^2) follows from
     sin(theta) + m cos(theta) = w with cos(theta) > 0;
 (2) X satisfies P(m, X) = (S + m R)^2 - kappa^2 (tau + m)^2 (R^2 + S^2) = 0,
     S = N X - Q, identically in (m, d, Q, sigma, kappa) once rho^2 = g;
 (3) numeric agreement with the angle chain a = arcsin(sigma/n),
     c = arcsin(n sin(a + phi)), theta = c - phi, X = d tan(theta)
     + Q (1 - m tan(theta))/(1 - m tau).
"""
import sympy as sp
import mpmath as mp

m, d, Q, sigma, kappa, rho = sp.symbols('m d Q sigma kappa rho', real=True)
tau = sigma / kappa
w = sigma + kappa * m
g = 1 + m**2 - w**2
N = 1 - m * tau
R = d * N - Q * m

# (1) the Snell branch. sin(theta) + m cos(theta) = w, cos(theta) > 0.
th = sp.symbols('theta', real=True)
t = (w * rho - m) / (1 - w**2)          # claimed tan(theta), rho = sqrt(g)
# cos(theta) = (rho + m w)/(1 + m^2), sin(theta) = (w - m rho)/(1 + m^2)
cth = (rho + m * w) / (1 + m**2)
sth = (w - m * rho) / (1 + m**2)
chk1a = sp.simplify((sth**2 + cth**2 - 1).subs(rho**2, g))
chk1b = sp.simplify((sth + m * cth - w))
chk1c = sp.simplify((sth / cth - t).subs(rho**2, g))
# sth/cth - t: rationalise
num = sp.expand((w - m*rho) * (1 - w**2) - (w*rho - m) * (rho + m*w))
num = sp.expand(num.subs(rho**2, g))
print("(1) sin^2+cos^2-1 =", chk1a, "; sin+m cos-w =", chk1b, "; tan identity numerator =", sp.simplify(num))

# (2) X satisfies P(m, X) = 0.
X = (Q * g - d * m * N + w * R * rho) / ((1 - w**2) * N)
S = N * X - Q
P = (S + m * R)**2 - kappa**2 * (tau + m)**2 * (R**2 + S**2)
P = sp.together(P)
Pn, Pd = sp.fraction(P)
Pn = sp.expand(Pn)
Pn = sp.expand(Pn.subs(rho**3, rho * g).subs(rho**2, g))
Pn = sp.expand(Pn.subs(rho**2, g))
print("(2) P(m, X) numerator after rho^2 -> g :", sp.simplify(Pn))

# also: X - R0 = R1 rho with the stated R0, R1, and (X - R0)^2 = R1^2 g
R0 = (Q * g - d * m * N) / ((1 - w**2) * N)
R1 = w * R / ((1 - w**2) * N)
print("    X - R0 - R1 rho =", sp.simplify(X - R0 - R1 * rho))

# (3) numeric control on an exact rational instance.
mp.mp.dps = 60
inst = dict(A=mp.mpf(1)/5, n=mp.sqrt(mp.mpf(409))/13, sigma=mp.mpf(3)/13, d=mp.mpf(100), Q=mp.mpf(2))
def chain(u, A, n, sigma, d, Q):
    s = A * u
    phi = mp.asin(s)
    a = mp.asin(sigma / n)
    c = mp.asin(n * mp.sin(a + phi))
    theta = c - phi
    mm = mp.tan(phi)
    tt = mp.tan(theta)
    tau_ = mp.tan(a)
    return d * tt + Q * (1 - mm * tt) / (1 - mm * tau_)
def closed(u, A, n, sigma, d, Q):
    s = A * u
    mm = s / mp.sqrt(1 - s**2)
    kap = mp.sqrt(n**2 - sigma**2)
    tau_ = sigma / kap
    ww = sigma + kap * mm
    gg = 1 + mm**2 - ww**2
    NN = 1 - mm * tau_
    RR = d * NN - Q * mm
    return (Q * gg - d * mm * NN + ww * RR * mp.sqrt(gg)) / ((1 - ww**2) * NN)
worst = mp.mpf(0)
for j in range(-9, 10):
    u = mp.mpf(j) / 9
    worst = max(worst, abs(chain(u, **inst) - closed(u, **inst)))
print("(3) max |chain - closed| over 19 tilts, 60 digits:", mp.nstr(worst, 5))
