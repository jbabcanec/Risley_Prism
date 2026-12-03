"""Target C: validated evaluation of the explicit recursion of
paper/P2_THEORY_2026_09_28/C_analyticity_tail.md (Theorem C.2) and of the
tail closed forms (Proposition C.4), in outward-rounded interval arithmetic
(mpmath.iv). This evaluates closed-form bounds over declared parameter
boxes; it runs no optics, no solver and no cases.

Regime box: every wedge |ax_i| <= ax_max, every index n_i in [n_lo, n_hi],
beam angle |beta| <= beta_max (both axes), |p| <= 5, gap g <= 15,
d_W <= 200. The index and beam intervals are cut into sub-boxes; on each
sub-box every quantity of the recursion is enclosed, and the worst sub-box
is propagated (every output bound is nondecreasing in the input bounds
ell_j, pi_j, |p_j0|, which is what makes prism-by-prism maximisation valid).
"""
import sys
from mpmath import iv, mpf

iv.prec = 60
PI = iv.pi


def I(lo, hi=None):
    return iv.mpf([lo, lo if hi is None else hi])


def up(x):
    return mpf(x.b)


def dn(x):
    return mpf(x.a)


def ivmax(x, y):
    return iv.mpf([max(x.a, y.a), max(x.b, y.b)])


class Fail(Exception):
    pass


def disk(n, S0, ea, rho):
    """Zeroth-order enclosures on the polydisc Delta(rho) (Lemma C.3):
    |a - S0| <= ea, |s| <= rho. Raises Fail if a regime inequality fails."""
    al0 = S0 / n
    k0 = iv.sqrt(1 - al0**2)
    C0 = iv.sqrt(1 - S0**2)
    eal = ea / n
    hk = eal * (2 * al0 + eal)
    if not hk.b < (k0**2).a:
        raise Fail('kappa')
    klo = iv.sqrt(k0**2 - hk)
    ek = hk / (k0 + klo)
    khi = k0 + ek
    if not (rho**2).b < 1:
        raise Fail('cphi')
    clo = iv.sqrt(1 - rho**2)
    ec = rho**2 / (1 + clo)
    chi = 1 + ec
    ahi = al0 + eal
    eu = eal * chi + al0 * ec + rho * khi
    uhi = al0 + eu
    if not (n * uhi).b < 1:
        raise Fail('tir')
    wlo = 1 - n**2 * uhi**2
    rwlo = iv.sqrt(wlo)
    er = n**2 * eu * (2 * al0 + eu) / (rwlo + C0)
    rwhi = C0 + er
    Dlo = iv.sqrt(1 - uhi**2)
    eD = ec * khi + ek + rho * ahi
    Dhi = k0 + eD
    evf = er * chi + C0 * ec + n * uhi * rho
    vhi = C0 + evf
    La = vhi * Dhi / (klo * rwlo)
    dev = n * k0 - C0
    adev = iv.mpf([0 if dev.a <= 0 <= dev.b else min(abs(dev.a), abs(dev.b)),
                   max(abs(dev.a), abs(dev.b))])
    Ls = vhi * (adev + n * eD + er) / (clo * rwlo)
    return dict(al0=al0, k0=k0, C0=C0, klo=klo, khi=khi, clo=clo, ahi=ahi,
                uhi=uhi, wlo=wlo, rwhi=rwhi, Dlo=Dlo, Dhi=Dhi, evf=evf,
                La=La, Ls=Ls)


def prism(n, S0, lam, pis, p0, G, r, N):
    """One prism, base = plate state, radial path cut into N equal segments
    (Theorem C.2 with the segment refinement of Remark C.2a).
    lam[k], pis[k]: bounds on the length of a_j and p_j over segment k.
    Returns (lam_out, pis_out, p0_next) as lists of point upper bounds."""
    r, p0, G = I(r), I(p0), I(G)
    lam_out, pis_out = [], []
    atot = mpf(0)
    btot = mpf(0)
    ptot = mpf(0)
    for k in range(N):
        atot += lam[k]
        ptot += pis[k]
        rho = r * I(k + 1) / N
        dr = r / N
        q = disk(n, S0, I(atot), rho)
        la = I(lam[k])
        lo = q['La'] * la + q['Ls'] * dr
        lam_out.append(up(lo))
        btot += up(lo)
        bhi = S0 + I(btot)
        vlo = q['C0'] - q['evf']
        if (bhi**2).b < 1:
            vlo = ivmax(vlo, iv.sqrt(1 - iv.mpf([min(bhi.a, 1), min(bhi.b, 1)])**2))
        if not vlo.a > 0:
            raise Fail('fwd')
        n_ = n
        Mghi = q['khi'] * q['rwhi'] / (q['Dlo'] * vlo)
        coefU = q['uhi'] * (1 / q['Dlo']**2 + n_**2 / q['wlo'])
        Mga = Mghi * (q['ahi'] / (n_ * q['klo']**2) + coefU * q['Dhi'] / (n_ * q['klo'])
                      + bhi * q['La'] / vlo**2)
        Mgs = Mghi * (coefU * q['Dhi'] / q['clo'] + bhi * q['Ls'] / vlo**2)
        thi = q['ahi'] / q['klo']
        Phi = p0 + I(ptot)
        po = (Mghi * I(pis[k]) + (Phi + 3 * thi) * (Mga * la + Mgs * dr)
              + 3 * Mghi * la / (n_ * q['klo']**3) + G * lo / vlo**3)
        pis_out.append(up(po))
    q0 = disk(n, S0, I(0), I(0))
    p0n = up(p0 + 3 * q0['al0'] / q0['k0'] + G * S0 / q0['C0'])
    return lam_out, pis_out, p0n


def chain(P, A, s, nbox=(1.3, 1.8), bmax=25.0, nsub=8, bsub=6, N=12,
          pmax=5.0, gmax=15.0, dWmax=200.0):
    """Upper bound M on sup |X - X_plate| over the polydisc |s_i| <= A cosh(s)
    for every system in the regime box; raises Fail if not certified."""
    es = iv.exp(I(s))
    r = up(I(A) * (es + 1 / es) / 2)
    worst = mpf(0)
    for jb in range(bsub):
        blo = bmax * jb / bsub
        bhi = bmax * (jb + 1) / bsub
        S0 = iv.sin(I(blo, bhi) * PI / 180)
        tb = up(iv.tan(I(bhi) * PI / 180))
        lam, pis, p0 = [mpf(0)] * N, [mpf(0)] * N, mpf(pmax) + 6 * tb
        for j in range(P):
            G = dWmax if j == P - 1 else gmax
            outs = []
            for jn in range(nsub):
                n = I(nbox[0] + (nbox[1] - nbox[0]) * jn / nsub,
                      nbox[0] + (nbox[1] - nbox[0]) * (jn + 1) / nsub)
                outs.append(prism(n, S0, lam, pis, p0, G, r, N))
            lam = [max(o[0][k] for o in outs) for k in range(N)]
            pis = [max(o[1][k] for o in outs) for k in range(N)]
            p0 = max(o[2] for o in outs)
        worst = max(worst, sum(pis))
    return worst


def tail_factor(P, Kmax, s):
    """Upper bound of sum_{|m|_1 > Kmax} exp(-s |m|_1) (Proposition C.4)."""
    q = iv.exp(-I(s))
    K = I(Kmax)
    if P == 2:
        t = 4 * q**(K + 1) * ((K + 1) - K * q) / (1 - q)**2
    elif P == 3:
        t = (4 * q**(K + 1) * ((K + 1)**2 - (2 * K**2 + 2 * K - 1) * q + K**2 * q**2)
             / (1 - q)**3 + 2 * q**(K + 1) / (1 - q))
    return up(t)


def scan(P, ax, **kw):
    """Certified (s, M) pairs on the grid s = 0.1, 0.2, ... up to the first
    failure of a regime inequality."""
    A = up(iv.sin(I(ax) * PI / 180))
    rows = []
    s = 0.1
    while s <= 6.0:
        try:
            M = chain(P, A, s, **kw)
        except Fail:
            break
        rows.append((s, M))
        s = round(s + 0.1, 2)
    return rows


if __name__ == '__main__':
    regimes = [('R1: n in [1.3,1.8], |beta| <= 25 deg', dict(nbox=(1.3, 1.8), bmax=25.0)),
               ('R2: n in [1.3,1.8], |beta| <= 5 deg', dict(nbox=(1.3, 1.8), bmax=5.0)),
               ('R3: n in [1.3,1.55], |beta| <= 5 deg', dict(nbox=(1.3, 1.55), bmax=5.0))]
    wedges = [float(a) for a in sys.argv[1:]] or [0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18]
    kmaxes = {2: (3, 4, 5, 6, 9), 3: (3, 4)}
    for name, kw in regimes:
        print(name)
        for P in (2, 3):
            print('  P=%d  ax_max  s_max  M(s_max/2)  | per Kmax: min over s of M(s) T_P(Kmax, s)  [s used]' % P)
            for ax in wedges:
                rows = scan(P, ax, **kw)
                if not rows:
                    print('       %5.1f   none' % ax)
                    continue
                smax = rows[-1][0]
                Mhalf = min(rows, key=lambda z: abs(z[0] - smax / 2))[1]
                cells = []
                for Kmax in kmaxes[P]:
                    sb, tb = min(((sv, M * tail_factor(P, Kmax, sv)) for sv, M in rows),
                                 key=lambda z: z[1])
                    cells.append('K%d %.3g [%.1f]' % (Kmax, float(tb), sb))
                print('       %5.1f   %4.1f  %9.4g  | %s' % (ax, smax, float(Mhalf), '  '.join(cells)))
                sys.stdout.flush()
