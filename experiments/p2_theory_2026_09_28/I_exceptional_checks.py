"""Target I: exact checks for the exceptional-set statements (sympy and
exact integer enumeration only; no optical evaluation).

1. Plate transfer (RAY_STATE_INVERSE section 1 with b = a): M = 1 and
   H = a/B = t / sqrt(n^2 + (n^2 - 1) t^2), t = a / sqrt(1 - a^2).
2. Zero wedge at position 2 (P = 2): the workpiece position depends on
   (g, d_W) only through g + d_W.
3. Zero wedge at position 1: position at the entry face of prism 2 is
   p + (6 + g) tan(beta) + 3 P_{n1}(tan beta).
4. Resonance collisions: for coprime (p, q), lattice vectors m != m' have
   the same frequency iff m - m' in Z (q, -p); a colliding pair exists in
   {|m|_1 <= Kmax} iff |p| + |q| <= 2 Kmax  (checked for |p|, |q| <= 12,
   Kmax <= 8), and the low-order collision lists quoted in the note.
5. Constants of the Kmax = 2 quadratic-form proof: for primitive d, d' with
   |d|_1, |d'|_1 <= 4, (|d|_inf + |d'|_inf) / |det(d, d')| <= 6.
6. Aliased strips: dist(d . N, 20 Z) is attained at j != 0 somewhere in the
   box only if |d|_1 >= 6 (for delta < 5/2).
7. For Kmax <= 10 and 0 < delta <= 1/10 no reduced centre c = 20 j / k lies
   within delta / k of a kink of the trapezoid density except c = 0 for the
   diagonal directions (this gives U = c1 delta - 2 delta^2 exactly).
"""
from fractions import Fraction
from math import gcd
import sympy as sp

# ---- 1. plate transfer -------------------------------------------------
a, n, t = sp.symbols('a n t', positive=True)
b = a
v = sp.sqrt(1 - b**2)
B = sp.sqrt(n**2 - a**2)
Z = a * b + B * v
M = B * (Z - 1) / (v * (n**2 - Z))
H = a * (Z - 1) / (v * (n**2 - Z))
# factor Z - 1 = v (B - v), n^2 - Z = B (B - v)
assert sp.simplify(sp.expand(Z - 1 - v * (B - v))) == 0
assert sp.simplify(sp.expand(n**2 - Z - B * (B - v))) == 0
M_s = B * v * (B - v) / (v * B * (B - v))
H_s = a * v * (B - v) / (v * B * (B - v))
assert sp.simplify(M_s - 1) == 0 and sp.simplify(H_s - a / B) == 0
at = t / sp.sqrt(1 + t**2)                      # a = sin(theta), t = tan(theta)
expr = (at / sp.sqrt(n**2 - at**2)) - t / sp.sqrt(n**2 + (n**2 - 1) * t**2)
assert sp.simplify(sp.radsimp(expr.subs({n: sp.Rational(3, 2), t: sp.Rational(2, 7)}))) == 0
assert sp.simplify(sp.powsimp(sp.simplify(expr), force=True)) == 0
print("1. plate transfer: M = 1, H = a/B = P_n(t) (sympy)")

# ---- 2. (g, d_W) enter only through g + d_W when prism 2 is a plate ----
g, dW, P1, M1, H1, tau1, n2 = sp.symbols('g d_W P_1 M_1 H_1 tau_1 n_2', real=True)
Pn2 = tau1 / sp.sqrt(n2**2 + (n2**2 - 1) * tau1**2)
X = (M1 * P1 + 3 * H1 + g * tau1) + 3 * Pn2 + dW * tau1   # entry of prism 2, plate, then d_W
assert sp.simplify(sp.diff(X, g) - sp.diff(X, dW)) == 0
c = sp.symbols('c', real=True)
assert sp.simplify(X.subs({g: g + c, dW: dW - c}) - X) == 0
print("2. zero wedge at position 2: record depends on g + d_W only (sympy)")

# ---- 3. plate displacement of a zero-wedge first prism ----------------
p, tb, n1 = sp.symbols('p tan_beta n_1', real=True)
Pn1 = tb / sp.sqrt(n1**2 + (n1**2 - 1) * tb**2)
entry1 = p + 6 * tb                     # source plane to first entry face
entry2 = 1 * entry1 + 3 * Pn1 + g * tb  # M = 1, H = P_{n1}, gap g
assert sp.simplify(entry2 - (p + (6 + g) * tb + 3 * Pn1)) == 0
print("3. zero wedge at position 1: entry position of prism 2 = p + (6+g) tan b + 3 P_n1(tan b) (sympy)")

# ---- 4. resonance collisions -------------------------------------------
def ball(k):
    return [(m1, m2) for m1 in range(-k, k + 1) for m2 in range(-(k - abs(m1)), k - abs(m1) + 1)]

for P in range(-12, 13):
    for Q in range(1, 13):
        if gcd(abs(P), Q) != 1:
            continue
        r = abs(P) + Q
        for km in range(1, 9):
            lam = ball(km)
            freq = {}
            coll = False
            for m in lam:
                f = m[0] * P + m[1] * Q
                if f in freq:
                    coll = True
                    mm = freq[f]
                    dd = (m[0] - mm[0], m[1] - mm[1])
                    # difference must be a multiple of (Q, -P)
                    assert dd[0] * (-P) - dd[1] * Q == 0
                freq.setdefault(f, m)
            assert coll == (r <= 2 * km), (P, Q, km)
print("4a. collisions inside |m|_1 <= Kmax iff |p|+|q| <= 2 Kmax (|p|,|q| <= 12, Kmax <= 8)")

def collisions(P, Q, k=2):
    lam = ball(k)
    groups = {}
    for m in lam:
        groups.setdefault(m[0] * P + m[1] * Q, []).append(m)
    return {f: ms for f, ms in groups.items() if len(ms) > 1}

for name, (P, Q) in {"N1 = N2 (p,q)=(1,1)": (1, 1), "N1 = -N2 (p,q)=(-1,1)": (-1, 1),
                     "N1 = 2 N2 (p,q)=(2,1)": (2, 1), "N2 = 2 N1 (p,q)=(1,2)": (1, 2),
                     "N1 = -2 N2 (p,q)=(-2,1)": (-2, 1)}.items():
    col = collisions(P, Q)
    print(f"4b. {name}: colliding groups among |m|_1 <= 2, by frequency k (units of nu):")
    for f in sorted(col):
        print(f"      k = {f:+d}: {col[f]}")

# ---- 5. Kmax = 2 constant ---------------------------------------------
prim = [(d1, d2) for d1 in range(-4, 5) for d2 in range(-4, 5)
        if 0 < abs(d1) + abs(d2) <= 4 and gcd(abs(d1), abs(d2)) == 1 and (d1 > 0 or (d1 == 0 and d2 > 0))]
worst = Fraction(0)
for i, d in enumerate(prim):
    for e in prim[i + 1:]:
        det = d[0] * e[1] - d[1] * e[0]
        if det:
            worst = max(worst, Fraction(max(map(abs, d)) + max(map(abs, e)), abs(det)))
assert worst <= 6
print(f"5. Kmax=2: max (|d|_inf+|d'|_inf)/|det| over primitive pairs = {worst} <= 6; {len(prim)} directions")

# ---- 6. aliasing needs |d|_1 >= 6 -------------------------------------
for s in range(1, 21):
    reach = Fraction(7, 2) * s          # max |d.N| on the box
    aliased = reach > 10                # nearest multiple of 20 can be nonzero only if |d.N| > 10
    assert aliased == (s >= 6)
print("6. |d.N| <= 7|d|_1/2 exceeds 10 (so j != 0 can be nearest) iff |d|_1 >= 6")

# ---- 7. no centre within delta/k of a kink (except c = 0, diagonal) ----
dl = Fraction(1, 10)
for km in range(1, 11):
    for d1 in range(0, 2 * km + 1):
        for d2 in range(-2 * km, 2 * km + 1):
            if not (0 < abs(d1) + abs(d2) <= 2 * km) or gcd(abs(d1), abs(d2)) != 1:
                continue
            if not (d1 > 0 or (d1 == 0 and d2 > 0)):
                continue
            A_, B_ = Fraction(7, 2) * abs(d1), Fraction(7, 2) * abs(d2)
            ks = {A_ + B_, abs(A_ - B_)}
            kmx = (2 * km) // (abs(d1) + abs(d2))
            for k in range(1, kmx + 1):
                jm = int((A_ + B_) * k / 20) + 1
                for j in range(-jm, jm + 1):
                    if (j == 0 and k != 1) or (j != 0 and gcd(abs(j), k) != 1):
                        continue
                    cc = Fraction(20 * j, k)
                    for kn in ks:
                        for sgn in (1, -1):
                            if abs(cc - sgn * kn) <= dl / k:
                                assert cc == 0 and kn == 0 and abs(d1) == abs(d2), (km, d1, d2, k, j)
print("7. kink condition verified for Kmax <= 10, delta <= 1/10")
print("all checks passed")
