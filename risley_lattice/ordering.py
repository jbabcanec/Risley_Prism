"""Shape-free ordering test on rotor boxes (speeds, phases, wedge signs), 2026-09-18.

Relies on the position being increasing in every tilt sine (checked at
313,000 admissible prior points, adversarial corners included; proof open).

Uses: the workpiece position is increasing in every tilt sine
s_i = A_i cos(gamma_i) (x axis) / A_i sin(gamma_i) (y axis) for the same
system.  For samples k, j:
  cos g_k - cos g_j = -2 sin((g_k+g_j)/2) sin((g_k-g_j)/2),
  sin g_k - sin g_j =  2 cos((g_k+g_j)/2) sin((g_k-g_j)/2),
with g_k - g_j = (k-j) w_i and (g_k+g_j)/2 = ay_i + (k+j) w_i / 2, both
affine in (ay_i, w_i): exact interval ranges over the box.  With the sign of
A_i known, the sign of every tilt difference is certain when both factors
have certain sign; if all three tilt differences are certainly >= 0 the
data must satisfy x_k >= x_j - 2 eta (and likewise for y).
"""
import numpy as np

from . import monotone as mono

K = 200
DEG = mono.DEG
OMEGA_K = mono.OMEGA_K
KK, JJ = np.triu_indices(K, 1)          # pairs k<j ... we use (k, j) with k > j below
PK, PJ = JJ, KK                          # k > j
SUMH = (PK + PJ) / 2.0
DIF = (PK - PJ) / 1.0


def sign_range(lo, hi):
    """Return +1 if [lo,hi] > 0, -1 if < 0, 0 if straddles."""
    return np.where(lo > 0, 1, np.where(hi < 0, -1, 0))


def tilt_diff_signs(box, axis):
    """Certain signs (+1/-1/0) of the tilt differences s_i(k) - s_i(j) for
    all pairs k > j, shape (3, npairs)."""
    lo, hi = box
    out = np.zeros((3, len(PK)), int)
    for i in range(3):
        # sign of A_i
        if lo[3 + i] >= 0:
            sA = 1
        elif hi[3 + i] <= 0:
            sA = -1
        else:
            continue
        w_lo, w_hi = OMEGA_K * lo[i], OMEGA_K * hi[i]
        a_lo, a_hi = lo[6 + i] * DEG, hi[6 + i] * DEG
        # half step: (k-j) w / 2
        hs_lo = np.minimum(DIF * w_lo, DIF * w_hi) / 2.0
        hs_hi = np.maximum(DIF * w_lo, DIF * w_hi) / 2.0
        s1_lo, s1_hi = mono.sin_range(hs_lo, hs_hi)
        sg1 = sign_range(s1_lo, s1_hi)
        # mean phase: ay + (k+j) w / 2
        m_lo = a_lo + np.minimum(SUMH * w_lo, SUMH * w_hi)
        m_hi = a_hi + np.maximum(SUMH * w_lo, SUMH * w_hi)
        if axis == 'x':
            f_lo, f_hi = mono.sin_range(m_lo, m_hi)
            sg2 = -sign_range(f_lo, f_hi)          # cos diff = -2 sin(mean) sin(half)
        else:
            f_lo, f_hi = mono.cos_range(m_lo, m_hi)
            sg2 = sign_range(f_lo, f_hi)           # sin diff = 2 cos(mean) sin(half)
        out[i] = sA * sg1 * sg2
    return out


def order_test(box, ydat, eta, return_count=False):
    """Return True if the box is excluded by an ordering violation."""
    nviol = 0; ncons = 0
    for ai, axis in enumerate(('x', 'y')):
        sg = tilt_diff_signs(box, axis)
        allpos = (sg == 1).all(0)
        allneg = (sg == -1).all(0)
        d = ydat[PK, ai] - ydat[PJ, ai]
        v1 = allpos & (d < -2 * eta)
        v2 = allneg & (d > 2 * eta)
        nviol += int(v1.sum() + v2.sum()); ncons += int(allpos.sum() + allneg.sum())
        if not return_count and nviol:
            return True
    if return_count:
        return nviol, ncons
    return False
