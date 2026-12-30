"""Audit of D_plate_state_reduction.md, Proposition 2.4 and the boxes of
sections 3 and 4. Computer-assisted proof by validated interval
arithmetic (mpmath.iv, outward rounded, 80-bit precision).

Part 1 evaluates every quoted constant as a rigorous enclosure.
Part 2 proves each guard lower bound of Proposition 2.4 on the WHOLE
one-prism box by adaptive bisection, without using the monotonicity
arguments of the note:

    S = sin(beta) in [0, sin 25 deg]   (beta <= 0 follows from the exact
                                       odd symmetry (S, s) -> (-S, -s),
                                       checked in AUDIT_D_optics.py)
    s = tilt sine in [-sin 18 deg, sin 18 deg]
    n in [1.3, 1.8]

with B = sqrt(n^2 - S^2), c = sqrt(1 - s^2), W = S c + B s = n sin(a + phi),
    entry tir   = 1 - S^2/n^2,          entry fwd = sqrt(1 - S^2/n^2) (= B/n),
    exit tir    = 1 - W^2,              exit fwd  = sqrt(1 - W^2) c + W s,
    exit graze  = 1 - (s/c)(S/B).

Part 3 checks the opposite-sign bound quoted in the proof.

Run from the repo root:
    python experiments/p2_theory_2026_09_28/AUDIT_D_guards.py
"""
from mpmath import iv, mp, mpf

iv.prec = 80
mp.prec = 80
ok_all = True


def report(name, cond):
    global ok_all
    ok_all = ok_all and bool(cond)
    print(f"{name:72s} {'OK' if cond else 'FAIL'}")


def lo(x):
    """Exact lower endpoint of an interval as an mpf."""
    return mp.make_mpf(x._mpi_[0]) if hasattr(x, '_mpi_') else x


def hi(x):
    """Exact upper endpoint of an interval as an mpf."""
    return mp.make_mpf(x._mpi_[1]) if hasattr(x, '_mpi_') else x


deg = iv.pi / 180
S25 = iv.sin(25 * deg)
s18 = iv.sin(18 * deg)
t25 = iv.tan(25 * deg)
n_lo, n_hi = iv.mpf(13) / 10, iv.mpf(18) / 10

print("Part 1: enclosures of the quoted constants")
print("  sin 18 deg  =", s18, "  (note: '= 0.3091'; value 0.309017)")
report("  sin 18 deg <= 0.3091 (valid as an upper bound only)", hi(s18) <= mpf('0.3091'))
report("  sin 18 deg < 0.30902 (so '= 0.3091' is not a correct rounding)", hi(s18) < mpf('0.30902'))
tanamax = S25 / iv.sqrt(n_lo**2 - S25**2)      # tan(arcsin(sin 25/1.3))
print("  tan a_max   =", tanamax)
e_tir = 1 - S25**2 / n_lo**2
e_fwd = iv.sqrt(e_tir)
print("  entry tir min =", e_tir, " entry fwd min =", e_fwd)
report("  entry tir > 0.8943", lo(e_tir) > mpf('0.8943'))
report("  entry fwd > 0.9456", lo(e_fwd) > mpf('0.9456'))
Wc = S25 * iv.cos(18 * deg) + iv.sqrt(n_hi**2 - S25**2) * s18
x_tir = 1 - Wc**2
x_fwd = iv.sqrt(1 - Wc**2) * iv.cos(18 * deg) + Wc * s18
x_grz = 1 - iv.tan(18 * deg) * tanamax
print("  corner W =", Wc, "\n  exit tir corner =", x_tir, "\n  exit fwd corner =", x_fwd,
      "\n  exit graze corner =", x_grz)
report("  corner W < 0.94262", hi(Wc) < mpf('0.94262'))
report("  exit tir at corner > 0.1114", lo(x_tir) > mpf('0.1114'))
report("  exit fwd at corner > 0.6087", lo(x_fwd) > mpf('0.6087'))
report("  theta_out at corner < 52.50 deg  <=>  cos theta_out > cos 52.50 deg",
       lo(x_fwd) > hi(iv.cos(iv.mpf('52.50') * deg)))
report("  exit graze at corner > 0.8883", lo(x_grz) > mpf('0.8883'))
Q2 = 5 + 21 * t25 + 6 * tanamax
Q3 = 5 + 36 * t25 + 9 * tanamax
P3 = 5 + 15 * t25 + 3 * tanamax
print("  |Q| (P=2) bound =", Q2, "\n  |Q| (P=3) bound =", Q3, "\n  |p'| bound =", P3)
report("  |Q| <= 16.86", hi(Q2) <= mpf('16.86'))
report("  |Q^(3)| <= 24.89", hi(Q3) <= mpf('24.89'))
report("  |p'| <= 13.03", hi(P3) <= mpf('13.03'))
r25 = 25 * deg
report("  25 deg = 0.4363 rad (rounded)", lo(r25) > mpf('0.43625') and hi(r25) < mpf('0.43635'))

# ------------------------------------------------------------ Part 2
print("\nPart 2: validated bisection over the whole one-prism box")


def guards(Sb, sb, nb):
    B = iv.sqrt(nb**2 - Sb**2)
    c = iv.sqrt(1 - sb**2)
    W = Sb * c + B * sb
    tir_e = 1 - Sb**2 / nb**2
    fwd_e = iv.sqrt(tir_e)          # code form: sf2 = sqv at a flat entry face
    one_m = 1 - W**2
    tir_x = one_m
    fwd_x = iv.sqrt(iv.mpf([max(lo(one_m), mpf(0)), hi(one_m)])) * c + W * sb
    grz_x = 1 - (sb / c) * (Sb / B)
    return {'entry tir': tir_e, 'entry fwd': fwd_e, 'exit tir': tir_x,
            'exit fwd': fwd_x, 'exit graze': grz_x}


thresholds = {'entry tir': mpf('0.8943'), 'entry fwd': mpf('0.9456'),
              'exit tir': mpf('0.1114'), 'exit fwd': mpf('0.6087'),
              'exit graze': mpf('0.8883')}
box0 = ((mpf(0), hi(S25)), (-hi(s18), hi(s18)), (lo(n_lo), hi(n_hi)))


def prove(key, thr, max_boxes=400000):
    stack = [box0]
    evals = 0
    min_width = mpf(1)
    while stack:
        box = stack.pop()
        evals += 1
        if evals > max_boxes:
            return False, evals, None
        Sb, sb, nb = (iv.mpf([a, b]) for a, b in box)
        # exit tir must be positive before sqrt(1 - W^2) is meaningful;
        # a box where it is not proved positive is split (no clipping result used)
        val = guards(Sb, sb, nb)[key]
        if key == 'exit fwd' and lo(guards(Sb, sb, nb)['exit tir']) <= 0:
            ok = False
        else:
            ok = lo(val) > thr
        if ok:
            continue
        widths = [(b - a) / (box0[i][1] - box0[i][0]) for i, (a, b) in enumerate(box)]
        i = max(range(3), key=lambda j: widths[j])
        a, b = box[i]
        if b - a < mpf('1e-12'):
            return False, evals, box
        mid = (a + b) / 2
        min_width = min(min_width, widths[i] / 2)
        left = list(box); left[i] = (a, mid)
        right = list(box); right[i] = (mid, b)
        stack.append(tuple(left)); stack.append(tuple(right))
    return True, evals, float(min_width)


for key, thr in thresholds.items():
    okk, nev, info = prove(key, thr)
    report(f"  {key} > {thr} on the whole box ({nev} boxes, finest rel. width {info})", okk)

# ------------------------------------------------------------ Part 3
print("\nPart 3: the opposite-sign bound in the proof of Proposition 2.4")
# For S >= 0 > s: |W| = |S c - B |s|| <= max(S c, B |s|). The sup of B |s| over
# the box is at S = 0, n = 1.8, |s| = sin 18: 1.8 sin 18 deg, not
# sqrt(1.8^2 - sin^2 25) sin 18 = 0.5407 as quoted.
quoted = mpf('0.5407')
sup_Bs = n_hi * s18
wrong = iv.sqrt(n_hi**2 - S25**2) * s18
print("  sqrt(1.8^2 - sin^2 25) sin 18 =", wrong, "(the quoted 0.5407)")
print("  1.8 sin 18                    =", sup_Bs, "(the correct sup of B|s|)")
report("  1.8 sin 18 > 0.5407: the quoted bound is too small", lo(sup_Bs) > quoted)
# the limit S -> 0+, s = -sin 18 is in the opposite-sign set and |W| -> 1.8 sin 18
eps_S = iv.mpf('1e-9')
W_near = eps_S * iv.cos(18 * deg) - iv.sqrt(n_hi**2 - eps_S**2) * s18
report("  witness S = 1e-9, s = -sin 18, n = 1.8 has |W| > 0.5407",
       lo(abs(W_near)) > quoted)
report("  corrected: arcsin(1.8 sin 18) < 33.80 deg (sin 33.80 > 1.8 sin 18)",
       lo(iv.sin(iv.mpf('33.80') * deg)) > hi(sup_Bs))
report("  corrected: 33.80 + 18 = 51.80 deg < 52.50 deg (conclusion unchanged)",
       mpf('51.80') < mpf('52.50'))
report("  corrected sup 0.5563 < corner value 0.9426 (max still at the corner)",
       hi(sup_Bs) < mpf('0.5563') and hi(sup_Bs) < lo(Wc))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECK FAILED")
