> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/D_plate_state_reduction.md)

# D. Pointwise reconstruction and plate-state reduction (P = 2)

2026-09-28. Target D of BRIEF.md. Everything below is proved in this note
except the two inputs it takes as black boxes: the coefficient bound of
target B and the tail bound of target C. Their constants are named in
section 0 and used as given. Exact symbolic checks of every identity used
are in `experiments/p2_theory_2026_09_28/D_plate_transfer.py` (sympy, all
checks pass) and the counting and summation identities and the numerical
constants quoted are in `experiments/p2_theory_2026_09_28/D_constants.py`.

Revised 2026-09-29 after the independent audit `AUDIT_D.md`; the changes
are listed in section 6.

## 0. Setting, notation, black boxes

Model, notation and geometry as in BRIEF.md section 1 and
`IDENTIFIABILITY_THEORY_2026_09_18.md` section 1. Angles in formulas are in
radians. For P = 2 the surfaces along z are

    entry face 1 at z = 6,   exit face 1 at z = 9,
    entry face 2 at z = 9 + g,   exit face 2 at z = 12 + g,
    workpiece at z = 12 + g + d_W,

the source plane is z = 0, and the beam on one axis starts at lateral
position p with tangent t_0 = tan(beta) (`_trace_axis`: p = beam_p + 6 t_0
at the first entry face; `core.py` builds the same distances).
`fmodel.py` has no P = 2 path (its loop is fixed at three prisms). The
P = 2 model is `core.py` with n_prisms = 2, which uses the same
per-interface code. A zero third wedge in `fmodel` is not the P = 2 model:
the trailing plate adds g t + 3 t / sqrt(n_3^2 + (n_3^2 - 1) t^2) after
prism 2, which is not a change of d_W.

Torus function. gamma = (gamma_1, gamma_2) in T^2 = (R / 2 pi Z)^2.
G_x(gamma), G_y(gamma) are the two workpiece coordinates as functions of
the phases, and Z(gamma) = G_x(gamma) + i G_y(gamma) is the complex torus
function with Fourier coefficients zeta_m, m in Z^2 (the convention of
Lemma D in the theory note). The record is z_k = Z(ay + omega t_k) + e_k,
t_k = k/20, k = 0..K-1, with |Re e_k| <= eta and |Im e_k| <= eta, hence
|e_k| <= sqrt(2) eta. Write T_K = t_{K-1} = (K - 1)/20 (T_200 = 9.95 s).

Lattice set. Lambda = {m in Z^2 : |m|_1 <= Kmax}, L = |Lambda|.

Black box B (coefficient recovery). E is the K x L matrix E_{k,m} =
exp(2 pi i (m . N) t_k), m in Lambda. B supplies sigma_min = sigma_min(K,
delta) > 0 with sigma_min(E) >= sigma_min, where delta is the minimum
circular separation of the lines m . N modulo 20 Hz over Lambda. Nothing
else from B is used: the least-squares estimate is defined here and its
error is derived here from sigma_min alone (Theorem 1), so only the
constant sigma_min is taken from B, not the form of its conclusion.

Black box C (tail). C supplies sigma_1, sigma_2 > 0 and M > 0 with

    |zeta_m| <= M exp(-sigma_1 |m_1| - sigma_2 |m_2|)     for all m in Z^2.

If C bounds the coefficients of G_x and of G_y separately by M_x and M_y,
then M = M_x + M_y works for Z, since zeta_m = zeta^x_m + i zeta^y_m. Write
s = min(sigma_1, sigma_2) and x_i = exp(-sigma_i).

Hypothesis R (rotor). Sections 1 (Theorem 1) and 2 assume the rotor
(N_1, N_2, ay_1, ay_2) is known exactly. Proposition 1.4 removes this and
carries an explicit rotor error through; it is the form target J needs.

## 1. Pointwise reconstruction

### Lemma 1.1 (counting and summation identities)

(a) L = L_2(Kmax) = 2 Kmax^2 + 2 Kmax + 1. The number of m in Z^2 with
|m|_1 = r is 4 r for r >= 1. For Z^3: L_3(Kmax) = (4 Kmax^3 + 6 Kmax^2 +
8 Kmax + 3)/3 and the number of m with |m|_1 = r is 4 r^2 + 2.

(b) For 0 < x < 1 and an integer R >= 1,

    sum_{r >= R} x^r = x^R / (1 - x),
    sum_{r >= R} r x^r = x^R (R - (R - 1) x) / (1 - x)^2,
    sum_{r >= R} r^2 x^r = x^R [R^2 (1 - x)^2 + 2 R x (1 - x) + x (1 + x)] / (1 - x)^3,
    sum_{k in Z} x^|k| = (1 + x)/(1 - x),   sum_{k in Z} |k| x^|k| = 2 x/(1 - x)^2.

Proof. (a) The points with |m|_1 = r in Z^2 are (+-r, 0), (0, +-r) and
(+-i, +-(r - i)) for 1 <= i <= r - 1: 4 + 4 (r - 1) = 4 r. Summing 1 + 4
sum_{r=1}^{Kmax} r gives L_2. In Z^3, fix m_3 = j with |j| <= r; the
remaining pair has |m|_1 = r - |j|, contributing 4 (r - |j|) points if
r - |j| >= 1 and 1 point if j = +-r: total 4 r + 2 sum_{j=1}^{r-1} 4 (r - j)
+ 2 = 4 r + 4 r (r - 1) + 2 = 4 r^2 + 2. Summing gives L_3. (b) Geometric
series and its first two derivatives, shifted to start at R. All six
identities are also checked by `D_constants.py` (enumeration for r <= 15,
resp. 10; sympy summation for the series). QED.

### Proposition 1.2 (explicit tail)

Under C, for every Kmax >= 0,

    tau(Kmax) := sum_{|m|_1 > Kmax} |zeta_m|
              <= 4 M e^{-s (Kmax + 1)} (Kmax + 1 - Kmax e^{-s}) / (1 - e^{-s})^2,

and the sup of the truncation over the torus obeys sup_gamma |sum_{|m|_1 >
Kmax} zeta_m e^{i m . gamma}| <= tau(Kmax). Also

    S_1 := sum_{m in Z^2} |m|_1 |zeta_m|
        <= M [ 2 x_1 (1 + x_2) / ((1 - x_1)^2 (1 - x_2)) + 2 x_2 (1 + x_1) / ((1 - x_2)^2 (1 - x_1)) ].

Proof. exp(-sigma_1 |m_1| - sigma_2 |m_2|) <= exp(-s |m|_1); group by r =
|m|_1 with 4 r points per shell and apply Lemma 1.1(b) with R = Kmax + 1.
For S_1, (|m_1| + |m_2|) x_1^|m_1| x_2^|m_2| summed over Z^2 factors into
the one-dimensional sums of Lemma 1.1(b). QED.

Values of tau(Kmax)/M from the formula (upper bounds, three digits):

| s | Kmax = 4 | 6 | 9 | 12 | 20 |
|---|---|---|---|---|---|
| 1/4 | 44.2 | 33.1 | 20.1 | 11.6 | 2.33 |
| 1/2 | 5.46 | 2.63 | 0.791 | 0.223 | 6.32e-3 |
| 1 | 0.238 | 4.38e-2 | 3.05e-3 | 1.95e-4 | 1.04e-7 |
| 2 | 1.09e-3 | 2.76e-5 | 9.69e-8 | 3.11e-10 | 5.63e-17 |

S_1/M at sigma_1 = sigma_2 = s: 512.0 (s = 1/4), 63.99 (1/2), 7.970 (1),
0.9508 (2).

### Theorem 1 (pointwise reconstruction, exact rotor)

Assume R, B and C, and L <= K. Let c_hat in C^L be the least-squares
solution

    c_hat = argmin_c sum_k | sum_{m in Lambda} c_m E_{k,m} - z_k |^2

(unique because sigma_min(E) > 0). E contains the frequencies but not the
phases, so c_hat estimates the coefficients referred to t = 0, c_m =
zeta_m e^{i m . ay}, not zeta_m. Define the reconstructed torus function
in the true phase coordinates

    Z_hat(gamma) = sum_{m in Lambda} c_hat_m e^{i m . (gamma - ay)},

G_hat_x = Re Z_hat, G_hat_y = Im Z_hat. Then for every gamma in T^2

    |Z_hat(gamma) - Z(gamma)| <= eps_G,
    |G_hat_x(gamma) - G_x(gamma)| <= eps_G,   |G_hat_y(gamma) - G_y(gamma)| <= eps_G,

with

    eps_G(eta, K, Kmax, delta, sigma, M)
        = sqrt(L_2(Kmax) K) (sqrt(2) eta + tau(Kmax)) / sigma_min(K, delta) + tau(Kmax),

tau(Kmax) from Proposition 1.2.

Proof. Write c_Lambda = (zeta_m e^{i m . ay})_{m in Lambda}. Since
Z(ay + omega t) = sum_m zeta_m e^{i m . ay} e^{2 pi i (m . N) t}, for each
k, z_k = (E c_Lambda)_k + r_k with r_k = e_k + sum_{|m|_1 > Kmax} zeta_m
e^{i m . (ay + omega t_k)}, so |r_k| <= sqrt(2) eta + tau(Kmax) and |r|_2
<= sqrt(K) (sqrt(2) eta + tau(Kmax)). The least-squares solution is c_hat
= E^+ z = c_Lambda + E^+ r with |E^+|_2 = 1/sigma_min(E) <= 1/sigma_min,
hence |c_hat - c_Lambda|_2 <= sqrt(K) (sqrt(2) eta + tau)/sigma_min. Since
Z(gamma) = sum_m c_m e^{i m . (gamma - ay)}, for any gamma

    Z_hat(gamma) - Z(gamma) = sum_{m in Lambda} (c_hat_m - c_m) e^{i m . (gamma - ay)}
                              - sum_{|m|_1 > Kmax} zeta_m e^{i m . gamma},

and |sum_Lambda (c_hat_m - c_m) e^{i m . (gamma - ay)}| <= sum_Lambda
|c_hat_m - c_m| <= sqrt(L) |c_hat - c_Lambda|_2 by Cauchy-Schwarz, while
the second sum is at most tau(Kmax). The per-axis bounds follow from
|Re w|, |Im w| <= |w|. QED.

The first version wrote Z_hat(gamma) = sum c_hat_m e^{i m . gamma}, without
the factor e^{-i m . ay}. That function approximates Z(gamma + ay), not
Z(gamma), and the statement was false for ay != 0 (exact counterexample in
`AUDIT_D.md`: error 2 |sin(ay_1/2)| = 0.3129 at ay_1 = 18 deg with eps_G <
1e-7). The bound eps_G is unchanged by the correction, since |e^{-i m .
ay}| = 1.

Remarks. (i) The bound holds at every point of the torus, visited by the
record or not; that is what section 2 needs, since the plate states of
prism 1 are in general not visited at sample times. (ii) L <= K is needed
for sigma_min(E) > 0. At K = 200 it forces Kmax <= 9 (L_2(9) = 181,
L_2(10) = 221). (iii) Separation. L distinct lines on the circle R / 20 Z
(Hz) have minimum circular separation delta <= 20/L Hz (pigeonhole). At
Kmax = 9, L = 181 and delta <= 0.1105 Hz; a separation of 1 Hz needs L <=
20 (Kmax <= 2) and 0.2 Hz needs L <= 100 (Kmax <= 6). If B delivers
sigma_min in the Montgomery-Vaughan form sigma_min^2 >= K - 1/delta' with
delta' = delta/20 cycles per sample, it gives a positive bound only when K
> 20/delta, and then sqrt(L K)/sigma_min <= sqrt(L) sqrt(K/(K - 20/delta)),
with sqrt(K/(K - 20/delta)) >= sqrt(K/(K - L)) because 20/delta >= L. At
K = 200, Kmax = 9 this factor is at least sqrt(200/19) = 3.2444, so the
smallest constants that form can give are

    eps_G <= 61.73 eta + 44.65 tau(9),

attained only if the 181 lines were exactly equally spaced; actual lattice
lines have smaller delta and a larger factor, or the form gives nothing (K
<= 20/delta). For P = 3, Kmax = 4, the factor is at least sqrt(200/71) =
1.678. These sentences depend on the form of B's constant and are not part
of the theorem. (iv) By Lemma A, G_x is even
in each gamma_i, so the coefficients of G_x are equal on each orbit
(+-m_1, +-m_2), and similarly for G_y up to signs; a least squares that
imposes this has fewer unknowns and a larger smallest singular value. The
theorem does not use it.

### Proposition 1.4 (rotor error carried through)

Let the rotor be known only as (N_hat, ay_hat) with |N_hat_i - N_i| <= dN
and |ay_hat_i - ay_i| <= dphi (radians), i = 1, 2. Build E_hat from
N_hat, E_hat_{k,m} = exp(2 pi i (m . N_hat) t_k), let sigma_min_hat > 0
be a lower bound for sigma_min(E_hat) (B applied to the estimated lines;
their separation is at least delta - 2 Kmax dN because |m . N_hat - m . N|
<= |m|_1 dN), let c_hat = E_hat^+ z and

    Z_hat(gamma) = sum_{m in Lambda} c_hat_m e^{i m . (gamma - ay_hat)}.

Then for every gamma in T^2 (gamma in the true phase coordinates)

    |Z_hat(gamma) - Z(gamma)| <= eps_G^rot
        := sqrt(L K) (sqrt(2) eta + tau(Kmax) + 2 pi T_K dN S_1) / sigma_min_hat
           + tau(Kmax) + dphi S_1,

with S_1 bounded in Proposition 1.2, and the same bound for each axis.

Proof. Put c_m = zeta_m e^{i m . ay}, so Z(ay + omega t) = sum_m c_m e^{i m
. omega t} and z_k = sum_{m in Lambda} c_m E_hat_{k,m} + r_k with

    r_k = e_k + sum_{|m|_1 > Kmax} c_m e^{i m . omega t_k}
          + sum_{m in Lambda} c_m (e^{i m . omega t_k} - e^{i m . omega_hat t_k}).

Since |e^{ia} - e^{ib}| <= |a - b| and |m . (omega - omega_hat)| <= 2 pi
|m|_1 dN, the last sum is at most 2 pi t_k dN sum_Lambda |m|_1 |zeta_m| <=
2 pi T_K dN S_1. So |r_k| <= sqrt(2) eta + tau + 2 pi T_K dN S_1 and
|c_hat - c_Lambda|_2 <= sqrt(K) (...)/sigma_min_hat as in Theorem 1. Then

    Z_hat(gamma) - Z(gamma) = sum_Lambda (c_hat_m - c_m) e^{i m . (gamma - ay_hat)}
        + sum_Lambda c_m (e^{i m . (gamma - ay_hat)} - e^{i m . (gamma - ay)})
        - sum_{|m|_1 > Kmax} zeta_m e^{i m . gamma},

because Z(gamma) = sum_m c_m e^{i m . (gamma - ay)}. The first sum is at
most sqrt(L) |c_hat - c_Lambda|_2, the second at most sum_Lambda |zeta_m|
|m . (ay - ay_hat)| <= dphi S_1, the third at most tau. QED.

Theorem 1 (as corrected) is the case dN = dphi = 0. For the assembly (J,
step 2): the rotor perturbation enters the per-sample residual as 2 pi T_K
dN S_1 with S_1 the |m|_1-weighted coefficient sum, and the sample vector
as sqrt(K) times that, not K times; the phase error enters separately as
dphi S_1. The drift term can be sharpened by keeping t_k: the vector norm
of the drift is at most 2 pi dN S_1 sqrt(sum_k t_k^2) = 2 pi dN S_1 T_K
sqrt(K (2K - 1)/(6 (K - 1))), which at K = 200 is 0.578 sqrt(K) T_K in
place of sqrt(K) T_K. Using B's constant at the estimated lines requires
delta - 2 Kmax dN > 0.

## 2. The plate state of prism 1

### Lemma 2.1 (per-axis face data depend on the tilt sine only)

In `_trace_axis` the exit face of prism i on the traced axis is described
by (sin phi, cos phi, m) = (u/nrm, q/nrm, u/q) with q = sqrt(w^2 + 1), nrm
= sqrt(u^2 + w^2 + 1), where u is the primary and w the secondary normal
component of that axis. Let s = u/nrm. Then

    cos phi = sqrt(1 - s^2),   m = s / sqrt(1 - s^2),

so the face data are functions of s alone; w enters the traced axis only
through s. For the x axis u = cos(gamma_i) tan(ax_i), w = sin(gamma_i)
tan(ax_i), so u^2 + w^2 + 1 = 1/cos^2(ax_i) and s = sin(ax_i) cos(gamma_i)
= A_i cos(gamma_i); for the y axis the roles of cos and sin are exchanged
and s = A_i sin(gamma_i). Consequently G_x(gamma) = H_x(A_1 cos gamma_1,
A_2 cos gamma_2) and G_y(gamma) = H_y(A_1 sin gamma_1, A_2 sin gamma_2) for
functions H_x, H_y of the tilt sines and the shape parameters only, which
is the statement of section 1 of the theory note, now proved for the exact
trace.

At the plate state of prism 1 for the x axis, cos(gamma_1) = 0, one has
u_1 = 0 and w_1 = +-tan(ax_1); the face data are (0, 1, 0) for either
value of w_1. The secondary tilt component does not enter the x position
at the plate state, nor anywhere else except through s_1.

Proof. 1 - s^2 = (nrm^2 - u^2)/nrm^2 = (w^2 + 1)/nrm^2 = (q/nrm)^2, and
q/nrm > 0, so cos phi = sqrt(1 - s^2). m = u/q = (u/nrm)/(q/nrm) =
s/sqrt(1 - s^2). No other line of `_trace_axis` reads w. The x-axis
substitution is cos(gamma) tan(ax) cos(ax) = sin(ax) cos(gamma). At u = 0
the three values are 0, q/q = 1, 0. QED (checks D0).

### Lemma 2.2 (flat interfaces and the plate)

Let n > 1 and let a ray of tangent t (direction theta, t = tan theta, |theta|
< pi/2) meet a flat interface (sin phi = 0, cos phi = 1).

(a) Entering glass of index n (`nrs = 1/n`): the refracted tangent is

    tau = tan a = t / sqrt(n^2 + (n^2 - 1) t^2),   sin a = sin(theta)/n,

with tir guard 1 - sin^2(theta)/n^2 = 1 - t^2/(n^2 (1 + t^2)) > 0 and fwd
guard cos a > 0.

(b) Leaving glass into air (`nrs = n`) from tangent tau of (a): the exit
tangent is t again, the tir guard is 1 - n^2 sin^2 a = cos^2 theta =
1/(1 + t^2) > 0 and the fwd guard is cos theta = 1/sqrt(1 + t^2) > 0.

(c) Plate. A prism whose exit face has s = 0 is a plate of thickness 3:
the propagation denominators 1 - m t are 1 on both propagation steps, the
ray inside travels with tangent tau over the glass path 3, leaves with
tangent t, and travels the gap G with tangent t. Its lateral position on
the next entry face is

    P_out = P_in + 3 tau + G t,   tau = t / sqrt(n^2 + (n^2 - 1) t^2),

with P_in its position on the plate's entry face. This holds for every
|theta| < pi/2 and every n > 1; no regime condition is needed.

(d) Tilted face. For a face with sin phi = s, cos phi = c and a ray inside
glass with direction a, `_trace_axis` computes sf0 = sin(c_out - phi) and
sf2 = cos(c_out - phi) with sin c_out = n sin(a + phi); so tan(theta_out) =
tan(c_out - phi), which is the per-axis law of BRIEF.md section 1.

Proof. (a) With si0 = t/sqrt(1 + t^2) = sin theta, si2 = cos theta, cy =
-si0, the code gives sf0 = si0/n = sin a and sf2 = sqrt(1 - si0^2/n^2) =
cos a, so tan a = sin(theta)/(n sqrt(1 - sin^2(theta)/n^2)) = t/sqrt(n^2 (1
+ t^2) - t^2). (b) sin a = tau/sqrt(1 + tau^2) = t/(n sqrt(1 + t^2)) by
direct substitution, so n sin a = sin theta, 1 - n^2 sin^2 a = cos^2
theta and sf0/sf2 = sin theta/cos theta = t. (c) `propagate`: den = 1 -
slope * tcur with slope 0, step = z_next - z, p <- p + step * tcur; the two
steps are 3 and G. (d) cy = -(c sin a + s cos a) = -sin(a + phi), sqv =
sqrt(1 - n^2 sin^2(a + phi)) = cos c_out, sf0 = n c sin(a + phi) - s cos
c_out = sin c_out cos phi - cos c_out sin phi, sf2 = n s sin(a + phi) + c
cos c_out = cos(c_out - phi). QED (checks D1a, D1b, D1c, D1d; sympy needs
n > 1 declared, which is done by writing n = sqrt(1 + k), k > 0).

### Lemma 2.3 (one-prism response)

Let a ray of tangent t_in enter the flat entry face of a prism of index n
at lateral position y (measured on the axis at that face), let the exit
face have tilt sine s (slope m = s/sqrt(1 - s^2)), and let the workpiece
plane be at distance d behind the exit face's base height. With tau =
t_in/sqrt(n^2 + (n^2 - 1) t_in^2) and t = tan(theta_out(s)) as in Lemma
2.2(d), the workpiece position is

    X(s) = d t + Q (1 - m t) / (1 - m tau),   Q = y + 3 tau.

The same formula is the transfer of `RAY_STATE_INVERSE.md` section 1:
with a = sin(theta_in), b = sin(theta_out), B = sqrt(n^2 - a^2), v =
sqrt(1 - b^2), Z = a b + B v and m = (b - a)/(B - v),

    M = B (Z - 1)/(v (n^2 - Z)) = (1 - m t)/(1 - m tau),   H = a (Z - 1)/(v (n^2 - Z)) = tau M,

so P_next = M P + 3 H + G b/v = M (P + 3 tau) + G t. At b = a (plate) M = 1
and H = a/B = tau, which is Lemma 2.2(c) again.

Proof. Glass path (`propagate` with slope m and base height 3 above the
entry face): den = 1 - m tau, step = (3 + m y)/(1 - m tau), so the ray
meets the exit face at lateral position y + tau (3 + m y)/(1 - m tau) and
height z_exit - z_entry = (3 + m y)/(1 - m tau). Air path to the plane at
height 3 + d above the entry face: step = 3 + d - (3 + m y)/(1 - m tau).
Hence X = y + (3 + m y)(tau - t)/(1 - m tau) + (3 + d) t, and

    y (1 - m tau) + (3 + m y)(tau - t) + 3 t (1 - m tau) = (y + 3 tau)(1 - m t),

which is the claim. For the second form, 1 - m t = (Z - 1)/((B - v) v)
and 1 - m tau = (n^2 - Z)/((B - v) B) by direct algebra with t = b/v, tau =
a/B, and H/M = a/B = tau. QED (checks D2, D2').

### Theorem 2 (plate-state reduction, P = 2)

Let theta be a two-prism system with n_1, n_2 > 1 and with all branch
guards positive along the traced rays at the configurations named below
(true in any declared regime on the whole torus). Write for one axis with
beam angle beta and offset p

    a_1 = arcsin(sin(beta)/n_1),   a_2 = arcsin(sin(beta)/n_2),
    y(beta, p) = p + (6 + g) tan(beta) + 3 tan(a_1),
    Q(beta, p) = y(beta, p) + 3 tan(a_2),

and X_{n, d, beta, Q}(s) for the one-prism response of Lemma 2.3 with t_in
= tan beta.

(x) For gamma_1 in {pi/2, 3 pi/2} and every gamma_2,

    G_x(gamma_1, gamma_2) = X_{n_2, d_W, beta_x, Q_x}(A_2 cos gamma_2),   Q_x = Q(beta_x, p_x):

the x record at the plate state of prism 1 is the one-prism response of
prism 2 to an incoming ray of direction beta_x and entry position
y(beta_x, p_x) = p_x + 6 tan beta_x + 3 tan(arcsin(sin beta_x / n_1)) + g
tan beta_x on the entry face of prism 2.

(y) For gamma_1 in {0, pi} and every gamma_2,

    G_y(gamma_1, gamma_2) = X_{n_2, d_W, beta_y, Q_y}(A_2 sin gamma_2),   Q_y = Q(beta_y, p_y).

(z) The two x plate states give the same function of gamma_2, and the two
y plate states likewise; the secondary tilt component of prism 1 (which
differs in sign between them) does not enter.

Proof. (x) By Lemma 2.1, at cos gamma_1 = 0 the x-axis face data of prism
1 are (0, 1, 0) for either sign of w_1, which proves (z) and reduces prism
1 to a plate of index n_1. The beam reaches the entry face 1 at position
p_x + 6 tan beta_x with tangent tan beta_x. Lemma 2.2(c) with G = g gives
the state at the entry face of prism 2: tangent tan beta_x, position
p_x + 6 tan beta_x + 3 tan a_1 + g tan beta_x = y(beta_x, p_x), height z =
9 + g. The remaining trace (interfaces j = 2, 3 and the final propagation)
reads only this state and the data of prism 2; the surface offsets are
(12 + g) - (9 + g) = 3 and d_W, so by Lemma 2.3 with y = y(beta_x, p_x),
n = n_2, d = d_W, t_in = tan beta_x, s = s_2 = A_2 cos gamma_2 it equals
X_{n_2, d_W, beta_x, Q_x}(A_2 cos gamma_2) with Q_x = y + 3 tan a_2. (y)
Identical with the y-axis primary component, whose tilt sine is A_i sin
gamma_i (Lemma 2.1), the y beam angle and offset, and the plate state sin
gamma_1 = 0. QED (check D3: the full symbolic two-prism trace at u_1 = 0
with a free w_1 equals the one-prism trace from the stated state, and that
equals the closed form).

### Proposition 2.4 (branch guards at the plate states are automatic)

For prism 1 at its plate state the guards are explicit (Lemma 2.2): tir
1 - sin^2(beta)/n_1^2 at the entry face and cos^2 beta at the exit face,
fwd cos a_1 and cos beta, graze 1 at both propagations; all positive for
|beta| < pi/2. For prism 2 the guards are those of the one-prism problem
at incidence beta, and on the prior box (|beta| <= 25 deg, |phi_2| <= 18
deg, 1.3 <= n_2 <= 1.8) they have the explicit lower bounds

    entry tir   1 - sin^2(beta)/n_2^2 >= 1 - sin^2(25 deg)/1.69 > 0.8943,
    entry fwd   cos a_2 >= cos(arcsin(sin 25 deg / 1.3)) > 0.9456,
    exit tir    1 - n_2^2 sin^2(a_2 + phi_2) >= 1 - 0.94262^2 > 0.1114,
    exit fwd    cos(theta_out) >= cos(52.50 deg) > 0.6087,
    exit graze  1 - |m_2 tau_2| >= 1 - tan(18 deg) tan(arcsin(sin 25 deg / 1.3)) > 0.8883,

and graze equals 1 at the flat entry face and at the workpiece. All exceed
the standard margins (0.05, 0.10, 0.10). Hence the one-prism problem of
section 3 is defined on the whole prior box and needs no regime condition
of its own.

Proof. Symmetry: the map (beta, phi) -> (-beta, -phi), that is (S, s) ->
(-S, -s) with S = sin beta, sends tau, m, sin c, theta_out and t to their
negatives and leaves every guard unchanged (the entry guards depend on
S^2; the exit tir on (n sin(a_2 + phi))^2; the exit fwd guard is cos
theta_out, which is even; the graze guard 1 - m tau is even). So it
suffices to take beta >= 0, with phi of either sign. Entry: sin^2 beta <=
sin^2(25 deg), n_2 >= 1.3; a_2 <= arcsin(sin 25 deg / 1.3) = 18.971 deg.
Exit tir: n sin(a_2 + phi) = S cos phi + sqrt(n^2 - S^2) sin phi. For
beta, phi >= 0 this is increasing in n, in phi (derivative sqrt(n^2 - S^2)
cos phi - S sin phi > 0) and in beta (derivative cos beta [cos phi - sin
phi S / sqrt(n^2 - S^2)], and sin(18 deg) sin(25 deg)/sqrt(1.69 - sin^2
25 deg) = 0.1062 < cos 18 deg), so its maximum is at the corner (25 deg,
18 deg, 1.8): 0.4226 * 0.9511 + 1.7497 * 0.3090 = 0.9426. For beta >= 0 >
phi, |S cos phi - sqrt(n^2 - S^2) sin |phi|| <= max(S cos phi, sqrt(n^2 -
S^2) sin |phi|) <= max(sin 25 deg, 1.8 sin 18 deg) = 0.5563 (the second
term is largest at S = 0, n = 1.8), so there the exit tir is at least 1 -
0.5563^2 = 0.690. Exit fwd: theta_out = c - phi with sin c = n sin(a_2 +
phi). For beta, phi >= 0, c - phi is increasing in phi (dc/dphi - 1 = n
cos(a_2 + phi)/cos c - 1 >= 0 because n^2 cos^2(a_2 + phi) >= 1 - n^2
sin^2(a_2 + phi) is n^2 >= 1), in beta (dc/da_2 > 0, da_2/dbeta > 0) and
in n (d sin c/dn = sin phi / cos a_2 > 0), so its maximum is at the same
corner: c = arcsin(0.94262) = 70.496 deg, theta_out = 52.496 deg < 52.50
deg. For beta >= 0 > phi, |c| <= arcsin(0.5563) = 33.80 deg and
|theta_out| <= 33.80 + 18 = 51.80 < 52.50 deg. Exit graze: |m_2| <= tan 18 deg, |tau_2| <=
tan(18.971 deg) (tau is increasing in |beta| and decreasing in n). The numbers are
evaluated in `D_constants.py` and rounded in the safe direction. QED.

## 3. One-prism data for target E

Definition of the data. Let Z_hat be the phase-referred reconstruction of
Theorem 1, Z_hat(gamma) = sum_{m in Lambda} c_hat_m e^{i m . (gamma -
ay)}, or that of Proposition 1.4 (with ay_hat), so that its argument is
the true phase; eps = eps_G (or eps_G^rot); G_hat_x = Re Z_hat, G_hat_y =
Im Z_hat. Without the factor e^{-i m . ay} the evaluations below would be
at gamma_1 = pi/2 + ay_1 and so on, and Theorem 2 would not apply. Define
for gamma in T

    X_hat_x(gamma) = (G_hat_x(pi/2, gamma) + G_hat_x(3 pi/2, gamma)) / 2,
    X_hat_y(gamma) = (G_hat_y(0, gamma) + G_hat_y(pi, gamma)) / 2.

(The averaging is optional; by Theorem 2(z) both terms estimate the same
value, and each alone also has error at most eps.)

Guarantee (Theorems 1 and 2). For every gamma in T,

    |X_hat_x(gamma) - X_{n_2, d_W, beta_x, Q_x}(A_2 cos gamma)| <= eps,
    |X_hat_y(gamma) - X_{n_2, d_W, beta_y, Q_y}(A_2 sin gamma)| <= eps,

where X_{n, d, beta, Q}(s) = d t(s) + Q (1 - m(s) t(s))/(1 - m(s) tau)
with tau = tan beta / sqrt(n^2 + (n^2 - 1) tan^2 beta), m(s) = s/sqrt(1 -
s^2), t(s) = tan(arcsin(n sin(arcsin(sin(beta)/n) + arcsin s)) - arcsin s).
The argument gamma is a known coordinate (the rotor is known, exactly or
within Proposition 1.4's dphi, which is already inside eps_G^rot). E may
evaluate the data at any gamma it likes; it receives a function on the
circle with a uniform error bound, not samples.

Unknowns of E and their declared boxes (from the prior of BRIEF.md):

| unknown | meaning | box |
|---|---|---|
| A_2 | sin(ax_2), signed tilt amplitude of prism 2 | 0 < abs(A_2) <= sin(18 deg) = 0.30902, either sign (see below) |
| n_2 | index of prism 2 | [1.3, 1.8] |
| d_W | workpiece distance | [50, 200] |
| beta_x, beta_y | incidence into prism 2 at the plate state, equal to the beam angles | -25 deg <= beta <= 25 deg (0.4363 rad) |
| Q_x, Q_y | Q(beta, p) = p + (6 + g) tan beta + 3 tan a_1 + 3 tan a_2 | abs(Q) <= 5 + 21 tan(25 deg) + 6 tan(arcsin(sin(25 deg)/1.3)) = 16.86 |

The Q bound uses |p| <= 5, g <= 15, n_i >= 1.3 and that tan(arcsin(sin
beta/n)) is increasing in |beta| and decreasing in n. If E prefers, it may
work with the y data re-indexed as X_hat_y(gamma + pi/2), which has the
same functional form A_2 cos gamma as the x data.

Sign of A_2. The joint change (A_i, ay_i) -> (-A_i, ay_i + pi) describes
the same physical prism twice (the normal components (cos gamma tan ax,
sin gamma tan ax) are unchanged), and the phase box |ay| <= 18 deg picks
one representative. With ay_2 fixed in its box (Hypothesis R), the sign
of A_2 is a shape unknown and can be negative (ax_2 in [-18, 0) deg is in
the prior). D therefore hands E the signed box above. If the sign is
known, E may assume A_2 > 0 after the explicit shift gamma -> gamma + pi of
both data functions when A_2 < 0: A_2 cos(gamma + pi) = |A_2| cos gamma
and A_2 sin(gamma + pi) = |A_2| sin gamma, so X_hat_x(gamma + pi) and
X_hat_y(gamma + pi) are within eps of X_{n_2, d_W, beta_x, Q_x}(|A_2| cos
gamma) and X_{n_2, d_W, beta_y, Q_y}(|A_2| sin gamma). Deciding the sign
from noisy data needs a margin that D does not supply; Proposition 3.1
states the form of that margin.

### Proposition 3.1 (sign of A_2 from the generator line, conditional)

Assume R, B, C, let rho = sqrt(K) (sqrt(2) eta + tau(Kmax))/sigma_min be
the coefficient error bound from the proof of Theorem 1, and assume in
addition a wedge floor |A_2| >= A_min > 0 and lower bounds g_x, g_y > 0 of
dH_x/ds_2 and dH_y/ds_2 over the tilt box of the system, with rho < A_min
(g_x + g_y)/2. Then sign(A_2) = sign(Re(c_hat_{e_2} e^{-i ay_2})).

Proof. By Lemma B and the proof of Lemma D in the theory note, zeta_{e_2}
= (a_{e_2} + b_{e_2})/2 with a_{e_2} = 2 <(dH_x/ds_2) A_2 sin^2 gamma_2>
(torus average), which has the sign of A_2 and modulus at least 2 |A_2|
g_x <sin^2 gamma_2> = |A_2| g_x; likewise b_{e_2} with g_y. So zeta_{e_2}
is real, has the sign of A_2 and |zeta_{e_2}| >= A_min (g_x + g_y)/2 >
rho. Since c_{e_2} e^{-i ay_2} = zeta_{e_2} and |c_hat_{e_2} - c_{e_2}| <=
|c_hat - c_Lambda|_2 <= rho, the real part of c_hat_{e_2} e^{-i ay_2} is
within rho of zeta_{e_2} and has its sign. QED.

The constants g_x, g_y and A_min are not supplied by D (Theorem T of the
theory note gives positivity of the derivatives; the explicit values 17 to
88 quoted there are per-instance certificates, not regime constants), so
this proposition is conditional on them.

Regime for E. The one-prism response is evaluated at s = A_2 cos gamma
over the whole circle, so E's data cover the full tilt interval [-A_2,
A_2] at incidence beta. By Proposition 2.4 the branch guards of the
one-prism problem hold on the whole prior box with margins at least
(0.111, 0.608, 0.888) for (tir, fwd, graze), so E needs no regime
condition beyond the prior box; the only regime conditions in the chain
are those of B and C for the reconstruction step.

What the plate states give for the upstream problem (target F), and what
they do not. From E's output, the entry position of the ray into prism 2
at the plate state is y = Q - 3 tan(arcsin(sin beta/n_2)) on each axis,
and

    y_x - 6 tan beta_x = p_x + g tan beta_x + 3 tan(arcsin(sin beta_x/n_1)),
    y_y - 6 tan beta_y = p_y + g tan beta_y + 3 tan(arcsin(sin beta_y/n_1)).

These are two equations for the four upstream unknowns (n_1, g, p_x, p_y);
the plate states alone leave a two-parameter family, and A_1 does not
appear at all. F must use the non-plate states (gamma_1 with cos gamma_1
!= 0), where the ray entering prism 2 depends on (A_1, n_1, beta, p, g)
through the tilted first prism; D supplies G_hat at those states with the
same eps, and E's inverse of prism 2 (with A_2, n_2, d_W known) turns each
into the entering ray. The plate-state equations above are then two exact
consistency constraints.

## 4. P = 3

Geometry: surfaces at z = 6, 9, 9 + g, 12 + g, 12 + 2g, 15 + 2g and the
workpiece at 15 + 2g + d_W; gamma in T^3; Lambda = {|m|_1 <= Kmax} in
Z^3 with L = L_3(Kmax) of Lemma 1.1.

### Theorem 3 (plate states for P = 3)

Let theta be a three-prism system with the guards positive at the named
configurations. With a_i = arcsin(sin(beta)/n_i):

(a) Two plate states at once. For cos gamma_1 = cos gamma_2 = 0 (four
points (gamma_1, gamma_2) in {pi/2, 3 pi/2}^2, all giving the same
function) and every gamma_3,

    G_x(gamma) = X_{n_3, d_W, beta_x, Q^(3)_x}(A_3 cos gamma_3),
    Q^(3)_x = p_x + (6 + 2 g) tan beta_x + 3 (tan a_1 + tan a_2 + tan a_3),

and for sin gamma_1 = sin gamma_2 = 0 the same for G_y with (beta_y, p_y).
The one-prism data for E are as in section 3 with these Q and with the box
|Q| <= 5 + 36 tan(25 deg) + 9 tan(arcsin(sin(25 deg)/1.3)) = 24.89.

(b) One plate state, first prism. For cos gamma_1 = 0 and every (gamma_2,
gamma_3), G_x(gamma) equals the P = 2 torus function G^(2)_x(gamma_2,
gamma_3) of the two-prism system (prisms 2 and 3 in this order, the same g
and d_W, beam angle beta_x and beam offset p'_x = p_x + g tan beta_x + 3
tan a_1). So Theorem 2 applies to it verbatim with p replaced by p', and
|p'| <= 5 + 15 tan(25 deg) + 3 tan(arcsin(sin(25 deg)/1.3)) = 13.03 in
place of |p| <= 5. Likewise for the y axis at sin gamma_1 = 0.

(c) One plate state, middle prism. For cos gamma_2 = 0 the x record as a
function of (gamma_1, gamma_3) is the response of prism 1, then a plate of
index n_2 and thickness 3, then prism 3. Let the ray leave prism 1 with
tangent t_1, and let P_1 be the lateral coordinate of that outgoing ray on
the base plane z = 9 of the exit face of prism 1 (P_1 = x_e (1 - m_1 t_1)
with x_e the hit point on the tilted face; P_1 = M_1 (P_0 + 3 tau_1) in the
notation of `RAY_STATE_INVERSE.md` section 1). The ray arrives at the
entry face of prism 3 with tangent t_1 and position P_1 + g t_1 + 3 t_1 /
sqrt(n_2^2 + (n_2^2 - 1) t_1^2) + g t_1. (With P_1 the hit point x_e
itself the formula would be off by -m_1 t_1 x_e.) This is not a two-prism system of
the model (the plate term 3 P_{n_2}(t_1) is the term in the proof of
Theorem 3 of the theory note); it is stated here for completeness and not
used.

Proof. (a) Apply Lemma 2.1 to prisms 1 and 2 and Lemma 2.2(c) twice, with
G = g both times: the state at the entry face of prism 3 is tangent tan
beta_x, position p_x + 6 tan beta_x + 3 tan a_1 + g tan beta_x + 3 tan a_2
+ g tan beta_x; then Lemma 2.3 with d = d_W. (b) After the first plate the
state at the entry face of prism 2 is (tan beta_x, p_x + 6 tan beta_x + 3
tan a_1 + g tan beta_x, z = 9 + g). In the P = 2 model with beam (beta_x,
p'_x) the state at the entry face of its first prism is (tan beta_x, p'_x
+ 6 tan beta_x, z = 6). The positions agree by the definition of p'_x. The
trace depends on the heights only through differences z_next - z
(`propagate`), and the remaining surfaces of the P = 3 chain, shifted by 3
+ g, are 6, 9, 9 + g, 12 + g, 12 + g + d_W, the P = 2 chain. (c) The
outgoing line through the hit point (x_e, 9 + m_1 x_e) with tangent t_1
crosses z = 9 at x_e - t_1 m_1 x_e = P_1 and the flat entry face of prism
2 (z = 9 + g) at P_1 + g t_1; then Lemma 2.2(c) applied to prism 2 with
P_in = P_1 + g t_1 and G = g. QED.

### Pointwise reconstruction for P = 3

Theorem 1 and Proposition 1.4 hold with L_3(Kmax) in place of L_2(Kmax),
and with the tail of Proposition 1.2 replaced by

    tau_3(Kmax) <= M sum_{r > Kmax} (4 r^2 + 2) e^{-s r}
                = M [4 S_2(Kmax + 1) + 2 S_0(Kmax + 1)],

S_2, S_0 the closed forms of Lemma 1.1(b) at x = e^{-s}, and S_1 <= M
sum_i (2 x_i/(1 - x_i)^2) prod_{j != i} (1 + x_j)/(1 - x_j). The proofs are
unchanged. At K = 200 the constraint L_3 <= K forces Kmax <= 4 (L_3(4) =
129, L_3(5) = 231). Values of tau_3(Kmax)/M, rounded up: at s = 1, 4.49
(Kmax = 2), 1.39 (4), 0.340 (6), 0.0326 (9); at s = 2, 0.123, 5.73e-3,
2.00e-4, 9.91e-7. The P = 3 reconstruction at K = 200 therefore needs s (the
smaller of the strip widths from C) well above 1 for the tail to be
small; this is a statement about the formula, not about any instance.

## 5. Constants for the assembly (J)

- L_2(Kmax) = 2 Kmax^2 + 2 Kmax + 1; Kmax <= 9 at K = 200.
- tau(Kmax) = 4 M e^{-s(Kmax+1)} (Kmax + 1 - Kmax e^{-s})/(1 - e^{-s})^2,
  s = min(sigma_1, sigma_2).
- S_1 = M [2 x_1 (1 + x_2)/((1 - x_1)^2 (1 - x_2)) + 2 x_2 (1 + x_1)/((1 - x_2)^2 (1 - x_1))],
  x_i = e^{-sigma_i}.
- eps_G = sqrt(L_2 K) (sqrt(2) eta + tau)/sigma_min + tau (exact rotor),
  for the phase-referred reconstruction Z_hat(gamma) = sum c_hat_m
  e^{i m . (gamma - ay)}.
- If B has the Montgomery-Vaughan form: at K = 200, Kmax = 9 the smallest
  possible constants are eps_G <= 61.73 eta + 44.65 tau(9) (equally spaced
  lines, delta = 20/181 Hz); actual lattice lines give larger constants or
  none. The figure 20.1 eta + 15.2 tau(9) of the first version (and of
  `J_assembly.md` step 4) rests on an impossible separation and is withdrawn.
- eps_G^rot = sqrt(L_2 K) (sqrt(2) eta + tau + 2 pi T_K dN S_1)/sigma_min_hat
  + tau + dphi S_1, T_K = (K - 1)/20, sigma_min_hat from B at the estimated
  lines (separation at least delta - 2 Kmax dN).
- E's input: X_hat_x, X_hat_y on the circle, sup error eps; unknowns and
  boxes as in the table of section 3; Q_x = p_x + (6 + g) tan beta_x + 3
  tan(arcsin(sin beta_x/n_1)) + 3 tan(arcsin(sin beta_x/n_2)), and the same
  for y; A_2 signed, 0 < |A_2| <= 0.30902. The sign decision needs the
  margin rho < A_min (g_x + g_y)/2 of Proposition 3.1, not supplied by D.
- Exact identities: Theorem 2 (P = 2) and Theorem 3 (P = 3) carry no
  constants; they hold wherever the model is defined.

Labels. Lemma 1.1, Proposition 1.2, Theorem 1, Proposition 1.4, Lemmas
2.1 to 2.3, Theorem 2, Proposition 2.4, Theorem 3: proved above.
Proposition 3.1: proved, conditional on constants (A_min, g_x, g_y) that
D does not supply. Nothing in this note is conjectural. Open, and not D's
target: the constants sigma_min (B), sigma and M (C), the rotor error (A),
the sign margin of Proposition 3.1, and the modulus of the one-prism
inverse (E).

## 6. Revision after audit (2026-09-29)

Changes made in response to `AUDIT_D.md`:

1. Theorem 1. The least-squares vector estimates c_m = zeta_m e^{i m .
   ay}, not zeta_m. The reconstruction is now Z_hat(gamma) = sum c_hat_m
   e^{i m . (gamma - ay)}; the first version omitted the factor e^{-i m .
   ay}, which made the statement false for ay != 0. eps_G is unchanged.
   Section 3 now uses the phase-referred reconstruction explicitly.
2. Remark (iii) of Theorem 1. The figure 20.1 eta + 15.2 tau(9) at delta =
   1 Hz is withdrawn: L lines on 20 Hz have separation at most 20/L Hz,
   0.1105 Hz at Kmax = 9. The Montgomery-Vaughan form gives at best eps_G
   <= 61.73 eta + 44.65 tau(9) there. `J_assembly.md` step 4 quotes the
   withdrawn figure (not edited here).
3. Proposition 2.4. The opposite-sign bound is 1.8 sin 18 deg = 0.5563
   (not 0.5407), giving |theta_out| <= 51.80 deg (not 50.73); the stated
   margins are unchanged. The odd symmetry (S, s) -> (-S, -s) used for
   beta < 0 is now stated.
4. Section 3. A_2 has a signed box; the reduction to A_2 > 0 is the
   explicit shift gamma -> gamma + pi of both data functions and needs the
   sign; deciding the sign under noise needs a margin D does not supply
   (Proposition 3.1 gives its form, conditional on A_min, g_x, g_y).
5. Theorem 3(c). P_1 is defined as the coordinate of the outgoing ray on
   the base plane z = 9 of the exit face of prism 1, and the proof of (c)
   is written out.
6. Minor. sin 18 deg written as 0.30902; the P = 3 tail values at s = 2
   rounded up (0.123, 9.91e-7), and `D_constants.py` now prints all tail
   values rounded up and the separation numbers of item 2, and computes the
   corrected opposite-sign bound. In `D_plate_transfer.py`, check D2 now
   tests the glass step itself, and the tautological D3 composition check
   is replaced by an exact end-to-end control at one rational point (full
   two-prism trace, prism 1 at its plate state with w_1 = 7/5, both sides
   in Q(sqrt(11690001)), equality decided exactly) with three negative
   controls. Building that control exposed a transcription error in the
   first version of the script, which gave the entry faces the exit-face
   orientation (harmless for prism 1 at its plate state, wrong for prism
   2); the script now uses flat entry faces as `_trace_axis` does. The
   note's derivation always used flat entry faces and is not affected.
7. Added remarks from the audit: `fmodel.py` has no P = 2 path, and a zero
   third wedge in `fmodel` is not the P = 2 model (section 0); the drift
   term of Proposition 1.4 can be sharpened by the factor 0.578 at K = 200,
   and B's constant at the estimated lines needs delta - 2 Kmax dN > 0.
   The audit's remark that a per-axis fit avoids the factor sqrt(2) on eta
   and uses the tail of one axis only is correct; the complex form is kept.
