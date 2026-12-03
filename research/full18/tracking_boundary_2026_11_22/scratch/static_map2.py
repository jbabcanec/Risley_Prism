"""Exploration: concave memoryless rim maps  psi' = g - m0*sqrt(x), then lock to the band.
Units A=1. e(x)=psi^2-x must stay in [-eps,eps]."""
import numpy as np
def scan(g, eps=0.01, n=20001, xmax=3.0):
    best = None
    x = np.linspace(0, xmax, n)
    for m0 in np.linspace(0.0, g*g/2, 400):
        psi = np.sqrt(eps) + g*x - (2/3)*m0*x**1.5
        e = psi**2 - x
        slope = g - m0*np.sqrt(x)
        band = 1/(2*np.maximum(psi,1e-9))
        d = slope - band
        # first index where d>=0 (catch-up starts), then next where d<=0 (lock)
        i1 = np.argmax(d >= 0)
        if d[i1] < 0: continue
        rest = d[i1:] <= 0
        if not rest.any(): continue
        i2 = i1 + np.argmax(rest)
        emin, eJ, emax = e[:i2+1].min(), e[i2], e[:i2+1].max()
        ok = emin >= -eps and emax <= eps
        cand = (max(-emin, emax), m0, emin, eJ, x[i1], x[i2], ok)
        if best is None or cand[0] < best[0]: best = cand
    return best
for g in (1.8, 2.0, 2.1, 2.197, 2.3, 2.5, 2.8, 3.0, 3.4):
    b = scan(g)
    print(f"g={g}: worst |e|={b[0]:.5f} at m0={b[1]:.3f}  emin={b[2]:.5f} eJ={b[3]:.5f} x_a={b[4]:.4f} x_J={b[5]:.4f} feasible={b[6]}")
