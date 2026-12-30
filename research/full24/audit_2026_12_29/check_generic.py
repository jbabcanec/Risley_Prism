"""Generic conditions of the proof note, evaluated at the reference setup x_0.

Levels L = 1, 2, 3: the chain of the first L prisms, with the screen at the plane of the
entrance vertex of prism L+1 (L < 3) or at the real screen (L = 3). Conditions:

  (N)  explicit nondegeneracy of the last prism
  (T1) the four zeros of the entrance radicand of the last prism are simple
  (T2) the product N of the exit radicand with its conjugate has eight simple zeros
  (T3) the growth constants kappa_1, kappa_2, kappa_3 are distinct
  (Lab) H_13, H_31, H_23, H_32 are not real   (Lemma 6.2 b)
  (S1) det Hess(log beta) != 0 for every root beta of (7.1) of the last prism  (L >= 2)
  (S4) spots with the entrance root of prism L-1 reversed differ from the four
       spots with physical earlier roots                                         (L >= 2)
(S2) for L = 3 is (S1) at L = 2, and (S3) at level L is (T1) at level L-1.
Floating point at 50 digits. Every number printed is the size of a quantity that has to be
nonzero. These are evaluations, not interval certificates. certify_generic.py proves the same
statements with interval arithmetic.
"""
import itertools

import mpmath as mp

from chain import REFERENCE, cx, dot, run, launch, at_plane, screen_z, spot, physical

mp.mp.dps = 50
CH = REFERENCE
# The proof needs the conditions at the configurations of sample times 0 and 1 of x_0.
CONFIGS = {k: [2 * mp.pi * N * k / CH["s"] for N in CH["N"]] for k in (0, 1)}
ANGLES = CONFIGS[0]


def incoming(L, up):
    """Momentum and entrance-plane point of the ray entering prism L (1-based) at earlier angles up."""
    ca = sum(CH["h"][j] + CH["gaps"][j] for j in range(L - 1))
    st = launch(CH) if L == 1 else run(CH, list(up) + [mp.mpf(0)], None, L - 1)[-1]
    return ca, st["q"], st["Z"], at_plane(st, ca)


def last_prism(L, up):
    ca, q, Z, p = incoming(L, up)
    a, b = cx(CH["sa"][L - 1]), cx(CH["sb"][L - 1])
    nu = CH["n"][L - 1] ** 2 - 1
    h = CH["h"][L - 1]
    zs = screen_z(CH, L)
    r = (q[0] / Z, q[1] / Z)
    zX = ca - p[1] / r[1]
    ell, da = zs - zX, ca - zX
    db = da + h
    Da, Db = 1 + a[0] * a[1], 1 + b[0] * b[1]
    Xab = 2 * a[0] - b[0] + b[1] * a[0] ** 2
    tau = 2 * (a[0] * h + da * (a[0] - b[0])) / Xab
    rho = (-a[0] ** 2 * Db + b[0] * Xab) / (a[0] * Db - Xab)
    rhom = (Db + b[1] * Xab) / (a[0] * Db - Xab)
    k = [-b[0] * ell, -a[0] * ell, -a[0] * tau + (ell - tau) * rho]
    lam = [(ell - 2 * db) / b[0], (ell - 2 * da) / a[0], (tau - 2 * da) / a[0] + (ell - tau) * rhom]
    return dict(ca=ca, q=q, Z=Z, p=p, a=a, b=b, nu=nu, h=h, zs=zs, ell=ell, da=da, Da=Da, Db=Db,
                Xab=Xab, kappa=k, lam=lam, Pi=[x * y for x, y in zip(k, lam)])


def pmul(u, v):
    out = [mp.mpc(0)] * (len(u) + len(v) - 1)
    for i, x in enumerate(u):
        for j, y in enumerate(v):
            out[i + j] += x * y
    return out


def padd(u, v):
    n = max(len(u), len(v))
    return [(u[i] if i < len(u) else 0) + (v[i] if i < len(v) else 0) for i in range(n)]


def roots(coeffs_ascending):
    return mp.polyroots(list(reversed(coeffs_ascending)), maxsteps=500, extraprec=400)


def min_gap(zs):
    return min(abs(x - y) for x, y in itertools.combinations(zs, 2))


def radicand_polys(P):
    """zeta^2 E_a^2 (degree 4) and zeta^4 N (degree 8) as ascending coefficient lists."""
    q, Z, a, b, nu, Da, Db = P["q"], P["Z"], P["a"], P["b"], P["nu"], P["Da"], P["Db"]
    pa = [-a[1] * q[0] / 2, Z, -a[0] * q[1] / 2]              # zeta * P_a
    A2 = padd(pmul(pa, pa), [0, 0, Da * nu])                   # zeta^2 * E_a^2
    V0 = (1 + (a[0] * b[1] + a[1] * b[0]) / 2) / Da
    pU = padd([-b[1] * q[0] / 2, Z, -b[0] * q[1] / 2], [-V0 * c for c in pa])   # zeta * U
    R2 = padd(padd(pmul(pU, pU), [V0 * V0 * c for c in A2]), [0, 0, -Db * nu])  # zeta^2 * R
    S1 = [2 * V0 * c for c in pU]                               # zeta * S
    N8 = padd(pmul(R2, R2), [-c for c in pmul(pmul(S1, S1), A2)])
    return A2, N8


def entrance_root(L, up, eta, sgn):
    P = last_prism(L, up)
    q, Z, a = P["q"], P["Z"], P["a"]
    c = mp.sqrt(P["Da"] * P["nu"])
    w = Z - 1j * eta * c
    return (w + sgn * mp.sqrt(w * w - a[0] * a[1] * q[0] * q[1])) / (a[0] * q[1])


def hessian_logbeta(L, up, eta, sgn):
    n = len(up)
    step = mp.mpf(10) ** -10

    def f(v):
        return mp.log(entrance_root(L, v, eta, sgn))

    H = mp.matrix(n, n)
    for i in range(n):
        for j in range(n):
            def shifted(di, dj):
                v = list(up)
                v[i] += di * step
                v[j] += dj * step
                return f(v)
            H[i, j] = (shifted(1, 1) - shifted(1, -1) - shifted(-1, 1) + shifted(-1, -1)) / (4 * step * step) \
                if i != j else (f([u + (step if t == i else 0) for t, u in enumerate(up)]) - 2 * f(list(up))
                                + f([u - (step if t == i else 0) for t, u in enumerate(up)])) / (step * step)
    return mp.det(H)


def main():
    global ANGLES
    ticks = [[2 * mp.pi * N * k / CH["s"] for N in CH["N"]] for k in range(23)]
    print("x_0 physical at the 23 sample times:", all(physical(CH, t) for t in ticks))
    for tick, ang in CONFIGS.items():
        ANGLES = ang
        print(f"\n===== configuration of sample time {tick}: angles {[mp.nstr(a, 5) for a in ang]} =====")
        levels()


def levels():
    for L in (1, 2, 3):
        up = ANGLES[:L - 1]
        P = last_prism(L, up)
        print(f"\nLevel {L}: earlier angles {[mp.nstr(u, 3) for u in up]}, physical there: "
              f"{physical(CH, list(up) + [ANGLES[L - 1]], L)}")
        a, b = P["a"], P["b"]
        nd = dict(q_minus=P["q"][1], alpha=a[0], beta=b[0], nu=P["nu"], ell=P["ell"], Xab=P["Xab"],
                  alphaDb_minus_Xab=a[0] * P["Db"] - P["Xab"], kappa3=P["kappa"][2])
        print("  (N)  sizes:", ", ".join(f"{k} {mp.nstr(abs(v), 4)}" for k, v in nd.items()))
        A2, N8 = radicand_polys(P)
        rA, rN = roots(A2), roots(N8)
        print(f"  (T1) four zeros of the entrance radicand, smallest separation {mp.nstr(min_gap(rA), 4)}")
        print(f"  (T2) eight zeros of N, smallest separation {mp.nstr(min_gap(rN), 4)},"
              f" end coefficients {mp.nstr(abs(N8[0]), 3)}, {mp.nstr(abs(N8[-1]), 3)}")
        k = P["kappa"]
        print("  (T3) |kappa_i - kappa_j|:", ", ".join(mp.nstr(abs(k[i] - k[j]), 4) for i, j in ((0, 1), (0, 2), (1, 2))))
        Pi, h = P["Pi"], P["h"]

        def H(i, j):
            e = (Pi[i - 1] - Pi[j - 1]) / (2 * h)
            return (e - Pi[j - 1] / e) / 2
        print(f"  (Lab) H_12 = {mp.nstr(H(1, 2), 8)} (should be h + d = {mp.nstr(P['zs'] - P['ca'], 8)}),"
              f" H_21 = {mp.nstr(H(2, 1), 8)}")
        print("        imaginary parts of H_13, H_31, H_23, H_32:",
              ", ".join(mp.nstr(mp.im(H(i, j)), 6) for i, j in ((1, 3), (3, 1), (2, 3), (3, 2))))
        if L >= 2:
            dets = [hessian_logbeta(L, up, eta, sgn) for eta in (1, -1) for sgn in (1, -1)]
            print("  (S1) |det Hess(log beta)| for the four roots:", ", ".join(mp.nstr(abs(x), 4) for x in dets))
            th = ANGLES[:L]
            setB = [spot(CH, th, [1] * (2 * L - 2) + [s1, s2], L) for s1 in (1, -1) for s2 in (1, -1)]
            setA = [spot(CH, th, [1] * (2 * L - 4) + [-1, s0, s1, s2], L)
                    for s0 in (1, -1) for s1 in (1, -1) for s2 in (1, -1)]
            gap = min(max(abs(x[0] - y[0]), abs(x[1] - y[1])) for x in setA for y in setB)
            own = min(max(abs(x[0] - y[0]), abs(x[1] - y[1])) for x, y in itertools.combinations(setB, 2))
            print(f"  (S4) smallest distance between a reversed-root spot and a physical-earlier spot {mp.nstr(gap, 4)};"
                  f" smallest distance among the four sheets of the last prism {mp.nstr(own, 4)}")


if __name__ == "__main__":
    main()
