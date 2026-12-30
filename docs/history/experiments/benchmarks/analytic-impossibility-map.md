> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/ANALYTIC_IMPOSSIBILITY_MAP.md)

# Analytic impossibility map for the independent-axis three-prism model

Written 2026-10-23. Companion script: `experiments/analytic_impossibility_map.py`.
Results: `experiments/results/analytic_map_2026_10_22/`.

## 0. What this is

A set of closed-form inequalities on the 18 parameters of the independent-axis
model (`reverse_problem_v2/core.py` as mapped by `risley_lattice/model.py`).
Each inequality is the complement of a named margin class (section 2). Any
machine satisfying one of them is provably not recoverable to tolerance tau in
every native coordinate from a record of length T with hard componentwise
position error eta. The proof in every case is a two-point construction: a
second admissible machine whose record differs from the first by at most 2 eta
on every sample and whose parameters differ by at least 2 tau in some
coordinate. Every constant is derived from the model, uniform over the class,
and stated as a number for the tabulated class margins. Nothing is fitted.

The constants are conservative. The user accepted conservative constants and
asked that no effort be spent tightening them; the verification in section 8
reports how loose they are.

What the map is not. It is not a statement about the solver. It does not cover
search failures, nor the solvable side (the per-instance certificates in
`risley_lattice/certify_det2.py` remain the only positive results). Flagging a
machine the noiseless campaign recovered is not a contradiction: the campaign
had no noise, the map speaks about eta > 0. Such cases are counted and
reported, nothing more.

Reference values throughout: eta = 1e-5 (and 1e-7), tau = 1e-3 in every native
coordinate (Hz, degrees, index, length units), T = 80 s with 1600 samples at
20 Hz. The constructions use the separation 2 tau+ with tau+ = tau (1 + 1e-6),
so that the interval certificate's strict comparison is robust; "recovered to
tolerance" means every coordinate error is strictly below tau, which is the
campaign's acceptance rule (error < 1e-3).

Standing rules observed: deterministic worst-case bounds only, no statistics,
physical assumptions stated explicitly (section 6), no solver runs, no
truth-initialized recovery. Witnesses are checked afterwards with the existing
interval certificate `risley_lattice.ambiguity.certify_pair`.

## 1. The model as traced

Both axes are traced independently with the same prism data. For one axis let
beta be the beam angle (bm_ax or bm_ay, radians), b the beam position (bm_px or
bm_py), and for prism i = 1, 2, 3 let n_i be the index, a_i = |ax_i| the wedge
magnitude (radians), gamma_i(t) = 2 pi N_i t + ay_i (radians) the rotation
angle, and c_i(t) = cos gamma_i(t) for the x axis, sin gamma_i(t) for the y
axis. The effective per-axis tilt of the exit face is phi_i(t) with

    sin phi_i = c_i(t) sin(ax_i),      |phi_i| <= a_i,      m_i = tan phi_i.

(From `fmodel._trace_axis`: u = c tan ax, w = c' tan ax, u^2 + w^2 = tan^2 ax,
so sin phi = u / sqrt(u^2 + w^2 + 1) = c sin ax.) The entry faces are flat.

Prism map. The state at the entry plane of prism i is (p, theta): lateral
position and ray angle to the axis. With Delta_1 = Delta_2 = THK + gap and
Delta_3 = THK + d_W (THK = 3, the distance from one entry plane to the next, or
to the workpiece),

    theta_1 = asin(sin theta / n)                 internal angle
    iota    = theta_1 + phi                       incidence on the exit face
    theta_r = asin(n sin iota)                    refracted angle to the face normal
    theta'  = theta_r - phi                       exit angle
    s       = (THK + m p) / (1 - m tan theta_1)   axial extent of the internal path
    p'      = p + Delta tan theta' - s (tan theta' - tan theta_1).

Initial state theta_0 = beta, p_0 = b + SRC tan beta (SRC = 6). The record is
F(t) = p_3(t). These are the formulas of `core.py` after the algebraic
restructure of `fmodel.py`: cy = -sin(theta + phi), sqv = cos theta_r,
sf0 = sin(theta_r - phi), sf2 = cos(theta_r - phi), and the intersection with
the plane z = z_0 + m p gives step = (z_0 + m p - z)/(1 - m t). `fmodel`'s
header records the proof of identity with `core.py` and the parity test.

Clamp. `core.py` evaluates sq = max(0, 1 - nr^2 cy^2). Past the critical
angle the square root is clamped to zero and the trace continues with a
nonphysical tangential direction. It does not return a gap or flag the
sample. Section 6 excludes this region by assumption.

## 2. The margin class

Every inequality below is stated on the class

    C(g, nu, a_min, a_max, beta_max, m_TIR)

of admissible machines (inside LO..HI of `model.py`) with the following
closed-form symbols. All are functions of the 18 parameters.

| symbol | definition | unit |
|---|---|---|
| g | min over pairs i < j of min(abs(N_i - N_j), abs(N_i + N_j)) | Hz |
| nu | min_i abs(N_i) | Hz |
| a_min | min_i abs(ax_i) | degrees (radians inside formulas) |
| a_max | max_i abs(ax_i) | degrees (radians inside formulas) |
| beta_max | max(abs(bm_ax), abs(bm_ay)) | degrees (radians inside formulas) |
| m_TIR | worst-case total-internal-reflection margin, section 6: min over both axes and the three prisms of margin_i = asin(1/n_i) - (u_i + a_i) along the worst-case angle chain | radians (degrees in tables) |

Box constants used at their extremes: n in [1.3, 1.8], gap <= 15, d_W <= 200,
|bm_p| <= 5, THK = 3, SRC = 6, |ax| <= 18 degrees, |beam angle| <= 25 degrees.

Reading of the map. For given (eta, tau, T) the map is a list of thresholds
a_INV, a_PHASE, a_SPEED, a_THIN (on a_min), nu_SIGN (on nu), g_PAIR (on g),
each an explicit function of the remaining class margins (m_TIR, a_max,
beta_max) and the box. A machine outside the class with those thresholds,
that is with a_min below one of the a thresholds, or nu below nu_SIGN with
nu >= tau+, or g in the PAIR window, or m_TIR <= 0, is provably not
recoverable (m_TIR <= 0 by the physical assumption, the others by two-point
witnesses). Machines inside the class are not claimed solvable; a later pass
screen can be stated on the same class with the same symbols.

The thresholds are monotone in m_TIR (larger margin, larger threshold), so a
machine with margin m may use the thresholds at m* = m. The script evaluates
every machine at its own (m_TIR, a_max, beta_max); the table in section 7
lists the thresholds on a grid.

## 3. The two-point principle and the segment bound

Lemma 3.1 (two points). Let a, b be admissible and max over samples and both
axes of |F_a(t) - F_b(t)| <= 2 eta. Then y = (F_a + F_b)/2 is a record with
componentwise error at most eta for both machines. Any estimator returns one
vector from y, so for every coordinate j it errs by at least |a_j - b_j|/2 on
a or on b. If |a_j - b_j| >= 2 tau, at least one of the two is not recovered
to tolerance tau (strict). No distribution enters.

Lemma 3.2 (segment). If a and b differ only in a set of coordinates J and the
whole segment between them stays in a region where |dF/d theta_j| <= G_j for
all samples, then max_t |F_a(t) - F_b(t)| <= sum over J of G_j |a_j - b_j|.
(Mean value theorem on each sample.) For speeds the derivative grows with t;
the constructions below cancel this by compensating the phase, which is why
they are written per rotation angle gamma_i rather than per N_i.

## 4. Uniform derivative bounds over the class (item 1)

### 4.1 Angle chain for one machine

Lemma 4.1. Let f(theta_1, phi) = asin(n sin(theta_1 + phi)) - phi on the set
where n |sin(theta_1 + phi)| < 1. Then d f/d phi = n cos iota / cos theta_r - 1
>= 0 (because n^2 cos^2 iota >= 1 - n^2 sin^2 iota is n^2 >= 1), and
d f/d theta_1 = n cos iota / cos theta_r > 0, and f is odd. Hence on
|theta_1| <= u, |phi| <= a: |f| <= f(u, a) = asin(n sin(u + a)) - a.

Consequence (worst-case chain, Lisa C1 re-derived). With s_1 = |beta| and for
i = 1, 2, 3

    u_i        = asin(sin s_i / n_i)
    iota_hat_i = u_i + a_i
    margin_i   = asin(1/n_i) - iota_hat_i
    s_{i+1}    = asin(n_i sin iota_hat_i) - a_i        (if margin_i > 0)

every sample satisfies |theta_in,i| <= s_i, |theta_1,i| <= u_i,
|iota_i| <= iota_hat_i, cos theta_r,i >= kappa_i := sqrt(1 - n_i^2 sin^2
iota_hat_i) > 0, |theta_out,i| <= s_{i+1} < pi/2. Proof: induction on i with
asin(sin theta / n) increasing in |theta|, Lemma 4.1 for the exit angle, and
a flat entry face so that the next incidence equals the previous exit angle.
Also 1 - m tan theta_1 >= 1 - tan a_i tan u_i > 0 because a_i + u_i <
asin(1/n_i) <= pi/2, and tan a tan u < 1 is a + u < pi/2.

m_TIR is the minimum of margin_i over both axes and i = 1, 2, 3 (with -inf for
prisms after a nonpositive margin). The uniform version of the chain for the
class with margin at least m*, wedges at most A and beam angles at most B:

    zeta   = cos m* - sqrt(1.3^2 - 1) sin m*        >= n_i sin iota_hat_i for all i
    kappa* = sqrt(1 - zeta^2)                        <= cos theta_r at every exit face
    s_1^u  = B
    u_i^u  = asin(sin s_i^u / 1.3)
    iota_i^u = min(u_i^u + A, asin(1/1.3) - m*)
    dev_i^u  = asin(1.8 sin iota_i^u) - iota_i^u          if 1.8 sin iota_i^u <= zeta
             = asin zeta - asin(zeta/1.8)                 otherwise
    s_{i+1}^u = min( asin zeta,  s_i^u + dev_i^u,  asin(1.8 sin(u_i^u + A)) - A [if 1.8 sin(u_i^u + A) < 1] ).

Justification. n sin(asin(1/n) - m*) = cos m* - sqrt(n^2 - 1) sin m* is
largest at n = 1.3, giving zeta. u_i is increasing in s_i and in 1/n_i. The
incidence is bounded both by u_i + a_i and, through the margin, by
asin(1/n_i) - m*. The deviation |theta_out - theta_in| = |theta_r - iota| =
asin(n sin iota) - iota is increasing in n and in iota, so its supremum over
{n <= 1.8, iota <= iota_i^u, n sin iota <= zeta} is at (1.8, iota_i^u) when
that point satisfies the cap, else on the curve n sin iota = zeta at the
smallest admissible iota, which is asin(zeta/1.8). The three candidates for
s_{i+1} are each valid upper bounds (the cap, the triangle inequality, and
Lemma 4.1 at n = 1.8, a = A).

### 4.2 Positions and auxiliary bounds

With M = tan A, T_i = tan s_i^u, Q_i = 1 + T_i^2, Delta_1 = Delta_2 = 18,
Delta_3 = 203 (box extremes):

    P_0   = 5 + 6 tan B                                     >= |p_0|
    D_i^- = 1 - M tan u_i^u                                 <= 1 - m tan theta_1
    S_i   = (THK + M P_{i-1}) / D_i^-                        >= |s|
    V_i   = min( T_{i+1} + tan u_i^u,  Q_{i+1} dev_i^u )     >= |tan theta' - tan theta_1|
    P_i   = P_{i-1} + Delta_i T_{i+1} + S_i V_i              >= |p_i|

The second form of V_i uses the mean value theorem: |tan theta' - tan theta_1|
<= sec^2(xi) |theta' - theta_1| with |xi| <= s_{i+1} and theta' - theta_1 =
theta_r - iota.

### 4.3 Local partial derivatives of one prism map

From the formulas of section 1 (theta_1 = asin(sin theta/n), theta_r =
asin(n sin iota), theta' = theta_r - phi):

    C := d theta'/d theta = cos theta cos iota / (cos theta_1 cos theta_r)        |C| <= C_hat_i = 1/(cos u_i^u kappa*)
    D := d theta'/d phi   = n cos iota / cos theta_r - 1                           0 <= D <= D_hat = 1.8/kappa* - 1
    E := d theta'/d n     = sin phi / (cos theta_1 cos theta_r)                    |E| <= E_hat_i = sin A /(cos u_i^u kappa*)
    d theta_1/d theta     = cos theta / sqrt(n^2 - sin^2 theta)                    <= 1/n <= 1/1.3
    d theta_1/d n         = -tan theta_1 / n

(E: d theta_r/d n = [sin iota + n cos iota d theta_1/d n]/cos theta_r =
[sin iota - cos iota tan theta_1]/cos theta_r = sin(iota - theta_1)/(cos
theta_1 cos theta_r). The bound on d theta_1/d theta: the function
cos theta/sqrt(n^2 - sin^2 theta) is decreasing in |theta|, its value at 0 is
1/n.)

For s = (THK + m p)/(1 - m t_1), t_1 = tan theta_1:

    ds/dp = m/(1 - m t_1),    ds/dm = (p + THK t_1)/(1 - m t_1)^2,    ds/dt_1 = s m/(1 - m t_1).

Position partials of p' = p + Delta tan theta' - s (tan theta' - tan theta_1):

    A := dp'/dp     = 1 - (ds/dp)(tan theta' - tan theta_1)                     |A| <= A_hat_i = 1 + M V_i / D_i^-
    B := dp'/dtheta = (Delta - s) sec^2 theta' C + s sec^2 theta_1 (dtheta_1/dtheta)
                      - (tan theta' - tan theta_1)(ds/dt_1) sec^2 theta_1 (dtheta_1/dtheta)
                    |B| <= B_hat_i = (Delta_i + S_i) Q_{i+1} C_hat_i + S_i sec^2 u_i^u / 1.3 + V_i S_i M sec^2 u_i^u /(1.3 D_i^-)
    dp'/dphi        = (Delta - s) sec^2 theta' D - (tan theta' - tan theta_1)(ds/dm) sec^2 phi
                    |.| <= Pi_hat_i = (Delta_i + S_i) Q_{i+1} D_hat + V_i (1 + M^2)(P_{i-1} + THK tan u_i^u)/(D_i^-)^2
    dp'/dn          = (Delta - s) sec^2 theta' E + s sec^2 theta_1 (dtheta_1/dn)
                      - (tan theta' - tan theta_1)(ds/dt_1) sec^2 theta_1 (dtheta_1/dn)
                    |.| <= N_hat_i = (Delta_i + S_i) Q_{i+1} E_hat_i + S_i sec^2 u_i^u tan u_i^u / 1.3 + V_i S_i M sec^2 u_i^u tan u_i^u /(1.3 D_i^-)

### 4.4 Downstream propagation and the gain table

theta_k does not depend on p, and p_k is affine in p_{k-1} with slope A_k.
Therefore, with F = p_3,

    dF/dp_i     = prod_{k > i} A_k                        |.| <= Acal_i := prod_{k > i} A_hat_k      (Acal_3 = 1)
    dF/dtheta_i = B_{i+1} prod_{k > i+1} A_k + C_{i+1} dF/dtheta_{i+1}
                                                          |.| <= Gcal_i := B_hat_{i+1} Acal_{i+1} + C_hat_{i+1} Gcal_{i+1}   (Gcal_3 = 0)

and for a parameter q of prism i, dF/dq = (dp_i/dq) dF/dp_i + (dtheta_i/dq) dF/dtheta_i.

Tilt chain. From sin phi = c sin(ax): dphi/dgamma = c' sin a / cos phi with
c'^2 = 1 - c^2 and cos^2 phi = 1 - c^2 sin^2 a, so (dphi/dgamma)^2 =
(1 - c^2) sin^2 a /(1 - c^2 sin^2 a) <= sin^2 a; and dphi/dax = c cos a / cos
phi with (dphi/dax)^2 = c^2 cos^2 a /(1 - c^2 sin^2 a) <= 1. Also
dgamma/dN = 2 pi t, dgamma/day = pi/180.

Gain table (uniform over the class, valid at every sample time t <= T):

| quantity | bound | per |
|---|---|---|
| dF/dphi_i | W_i^phi := Pi_hat_i Acal_i + D_hat Gcal_i | radian of tilt |
| dF/dgamma_i | W_i := sin a_i W_i^phi | radian of rotation angle |
| dF/day_i | W_i pi/180 | degree |
| dF/dax_i | W_i^phi pi/180 | degree |
| dF/dN_i | 2 pi t W_i <= 2 pi T W_i | Hz |
| dF/dn_i | G_i^n := N_hat_i Acal_i + E_hat_i Gcal_i | unit index |
| dF/dd_W | T_4 | length |
| dF/dgap | T_2 Acal_1 + T_3 Acal_2 | length |
| dF/dbm_p | Acal_0 = A_hat_1 A_hat_2 A_hat_3 | length |
| dF/dbeam angle | (6 (1 + tan^2 B) Acal_0 + Gcal_0) pi/180, with Gcal_0 = B_hat_1 Acal_1 + C_hat_1 Gcal_1 | degree |

W_i^phi and G_i^n depend on the position i through Delta_i and the chain;
W_max := max_i W_i^phi is the position-free constant used in the class forms.
The script checks this table against the exact Jacobian of `fmodel.forward_iv`
(section 8).

## 5. The inequalities

Each statement names the class symbol it bounds, the witness machine b, the
record-difference bound from Lemma 3.2 and the gain table, and the resulting
condition. "pp" denotes the per-prism form that the script also evaluates
(same constants, the prism's own wedge and position); the class form uses
a_min, a_max and W_max.

### 5.1 PHASE (a_min): wedge orientation not resolvable

b = a with ay_i shifted by 2 tau+ degrees (direction chosen inside the box).
Only gamma_i changes, by 2 tau+ pi/180 at every t; the chain is unchanged.
|F_a - F_b| <= W_i (2 tau+ pi/180). Condition

    sin(a_i) W_i^phi tau+ pi/180 <= eta,            class form: sin(a_min) W_max tau+ pi/180 <= eta,

that is a_min < a_PHASE := asin( eta / (tau+ (pi/180) W_max) ). Then ay_i is
not recoverable to tau.

### 5.2 INV (a_min): invisible wedge (item 3)

b = a with ax_i = 0 and N_i shifted by 2 tau+ (inside the box). With ax_i = 0
the record does not depend on N_i or ay_i at all (u_i = w_i = 0 in the
trace), so F_b equals the record of a with its wedge removed. Along the
segment from ax_i to 0 the margins only grow and every constant is
nonincreasing in the wedge, so |F_a - F_b| <= W_i^phi a_i (|dphi/dax| <= 1).
Condition

    W_i^phi a_i <= 2 eta,            class form: a_min < a_INV := 2 eta / W_max      (radians).

Then N_i is not recoverable to tau; ay_i is not recoverable to any tolerance
below half its range.

### 5.3 SPEED (a_min, T): phase-compensated speed

b = a with N_i + s and ay_i - 180 T s degrees, s = +-2 tau+ (inside the box).
The rotation angle changes by 2 pi s (t - T/2), at most pi |s| T on
0 <= t <= T. |F_a - F_b| <= W_i pi T 2 tau+. Condition

    sin(a_i) W_i^phi pi T tau+ <= eta,            class form: a_min < a_SPEED := asin( eta / (pi T tau+ W_max) ).

Then N_i is not recoverable to tau. SPEED implies PHASE (pi T tau+ >
tau+ pi/180 for T > 1/180 s); it is listed because it carries the T
dependence of the speed floor.

### 5.4 SIGN (nu, T): the zero-speed stratum and its neighbourhood

b = a with N_i replaced by -N_i. The rotation angle changes by 4 pi N_i t, at
most 4 pi |N_i| T. |F_a - F_b| <= W_i 4 pi |N_i| T, and the separation in
N_i is 2 |N_i|. Condition

    tau+ <= |N_i| <= eta / (2 pi T W_i),          class form: tau+ <= nu <= nu_SIGN := eta / (2 pi T sin(a_max) W_max).

At N_i = 0 exactly the two machines coincide and nothing is claimed; the
static prism's (ax_i, ay_i) are determined by the static tilt (u, w) up to
the twin ax -> -ax, ay -> ay + 180 which leaves the ay box. Aliases
N_i + 20 m Hz give identical samples at 20 Hz but lie outside the speed box.

### 5.5 PAIR (g, T): pair merge with compensated phases (item 2)

For a pair (i, j) let k be the prism of the pair with the smaller wedge, o the
other, and let the target speed be N_o (co-rotating merge, cost |N_k - N_o|) or
-N_o (sign-mirrored merge, cost |N_k + N_o|). b = a with N_k moved to the
target, a change of Delta_N with |Delta_N| = g_pair, and ay_k moved by
-180 T Delta_N degrees (must stay in the box). As in 5.3,
|F_a - F_b| <= W_k pi T g_pair. The separation is g_pair in N_k and
180 T g_pair degrees in ay_k. Condition

    2 tau+ / (180 T) <= g_pair <= 2 eta / (pi T W_k),
    class form: 2 tau+ / (180 T) <= g <= g_PAIR := 2 eta / (pi T sin(a_max) W_max), compensated phase in box.

Remarks. (i) The merged machine with the harmonic split delta_k = g W_o/(W_k +
W_o), delta_o = g W_k/(W_k + W_o) used in `hardware.pair_merge_frontier`
gives |F_a - F_b| <= pi T (W_k delta_k + W_o delta_o) = 2 pi T g W_k W_o/(W_k
+ W_o), hence the infeasible gap eta (W_k + W_o)/(pi T W_k W_o). The
docstring and code of `hardware.py` state twice that value; the derivation
here does not support the extra factor 2 (not changed, `risley_lattice/` is
not touched). (ii) Moving one prism dominates the harmonic split for the
two-point purpose. (iii) The statement at g_pair -> 0 is empty: exactly equal
speeds carry no two-point ambiguity in this model (section 5.7), and the
paraxial continuous family of co-rotating prisms is only a near-ambiguity
whose exact-model residual is not bounded here. (iv) PAIR is implied by
PHASE whenever the moved prism's wedge satisfies 5.1; its content is the T
scaling g_PAIR proportional to 1/T.

### 5.6 THIN (a_min): thin-wedge glass/angle trade (item 4)

Construction. For prism i with index n and wedge a let delta = +-2 tau+ (sign
inside the glass box), n' = n + delta, and

    d(x, nu) = sqrt(nu^2 + (nu^2 - 1) x) - 1        (= n cos theta_1 / cos theta - 1 at tan^2 theta = x),
    X_i = tan^2 s_i^u,   x* = X_i / 2,   rho = d(x*, n) / d(x*, n'),
    sin(ax_i') = rho sin(ax_i),
    bm_px' = bm_px - THK [pi(beta_x, n') - pi(beta_x, n)],   bm_py' likewise,   pi(theta, nu) = tan(asin(sin theta / nu)).

d(x, nu) is the first-order deviation coefficient d theta'/d phi at phi = 0
and incidence theta with tan^2 theta = x; at normal incidence it is nu - 1, so
rho sin(ax) is the exact-model version of (n - 1) tan(ax) = const. The beam
shift compensates the lateral displacement of the ray inside the plate,
THK [tan theta_1(n') - tan theta_1(n)], which does not vanish with the wedge:
without it the trade changes the record by about THK |delta| tan theta_1 / n
(6e-4 for delta = 2e-3 at 10 to 25 degrees of incidence), far above 2 eta, and
the family would be empty. This compensation is exact for prism 1, whose
incidence is the constant beam angle; for prisms 2 and 3 the incidence is
modulated by the upstream deflections and the residual is bounded below.

Exit-angle mismatch. Let Psi(theta, sigma, nu) = asin(nu sin(asin(sin
theta/nu) + asin sigma)) - asin sigma - theta be the deviation of one prism
with internal-face tilt sine sigma. At every t the two machines have (sigma,
n) and (rho sigma, n') with the same incidence theta, sigma = c(t) sin a. On
the path nu_lambda = n + lambda delta, sigma_lambda = (1 + lambda (rho - 1))
sigma,

    d/dlambda Psi = delta [ d_nu Psi + kappa_lambda sigma_lambda d_sigma Psi ],   kappa_lambda = (rho - 1) / (delta (1 + lambda (rho - 1))).

Write I(theta, sigma, nu; kappa) = d_nu Psi + kappa sigma d_sigma Psi. Since
Psi(theta, 0, nu) = 0 for all nu, I(theta, 0, nu; kappa) = 0, and

    I = sigma H_0(x, nu, kappa) + (sigma^2 / 2) d^2_sigma I(theta, sigma~, nu; kappa),
    H_0(x, nu, kappa) = d_nu d(x, nu) + kappa d(x, nu).

Cancellation at x*. By the definition of rho, (rho - 1) d(x*, n') = d(x*, n) -
d(x*, n') = -delta d_nu d(x*, nu_bar) for some nu_bar between n and n', so
kappa_lambda = -d_nu d(x*, nu_bar) / d_lin(lambda) with d_lin(lambda) =
d(x*, n') + lambda (d(x*, n) - d(x*, n')) between d(x*, n) and d(x*, n').
Hence

    |H_0(x*, nu_lambda, kappa_lambda)| <= |d_nu d(x*, nu_lambda) - d_nu d(x*, nu_bar)| + d_nu d(x*, nu_bar) |d(x*, nu_lambda) - d_lin| / d_lin
                                        <= |delta| H*,   H* = (1 + x*) x* / n_<^3 + (1 + x*)^2 / d(x*, n_<),

using d_nu d = nu (1 + x)/R <= 1 + x, d^2_nu d = -(1 + x) x / R^3,
R = sqrt(nu^2 + (nu^2 - 1) x) >= nu, n_< = min(n, n'). Away from x*,
|H_0(x, .) - H_0(x*, .)| <= |x - x*| sup |d_x H_0| with

    d_x H_0 = nu (nu^2 + 1 + (nu^2 - 1) x) / (2 R^3) + kappa (nu^2 - 1) / (2 R),

whose supremum H_x over x in [0, X_i], nu in [n_<, n_>], kappa between
kappa_0 = (rho - 1)/delta and kappa_1 = kappa_0/rho is computed rigorously
by interval evaluation on sub-boxes (both pieces are monotone in nu and x;
`sup_Hx` in the script). At x* and exact kappa this derivative equals
-nu (R* - 1)/(2 R*^3), about -(n - 1)/(2 n^2) at normal incidence, which is
the size of the oblique-incidence leak of the trade. Since x(t) = tan^2
theta_in(t) lies in [0, X_i], |x - x*| <= X_i/2.

Second-order remainder. With w = (1 - sigma^2)^(-1/2) and the phi
derivatives D = n cos iota/cos theta_r - 1, D_2 = n (n^2 - 1) sin iota /cos^3
theta_r, D_3 = n (n^2 - 1) cos iota (1 + 2 n^2 sin^2 iota)/cos^5 theta_r,
d_nu D = cos iota/cos^3 theta_r - (n^2 - 1) sin iota tan theta_1 /cos^3 theta_r,
d_nu D_2 = sin iota (3 n^2 - 1 - 2 n^2 sin^2 iota)/cos^5 theta_r - (n^2 - 1) cos
iota (1 + 2 n^2 sin^2 iota) tan theta_1 /cos^5 theta_r (derivatives at fixed
theta, phi, using d theta_1/d nu = -tan theta_1/nu):

    d_sigma Psi   = D w,     d^2_sigma Psi = D_2 w^2 + D sigma w^3,     d^3_sigma Psi = D_3 w^3 + 3 D_2 sigma w^4 + D (1 + 2 sigma^2) w^5,
    d^2_sigma I   = (d_nu D_2) w^2 + (d_nu D) sigma w^3 + kappa (2 d^2_sigma Psi + sigma d^3_sigma Psi).

Every term is bounded at the class corner (iota = iota_i^u, theta_1 = u_i^u,
nu = n_> = max(n, n'), cos theta_r >= kappa*, sigma <= sin a_>, w <= 1/cos
a_>, a_> = max(a, a'), |kappa| <= K_kappa = max(|kappa_0|, |kappa_1|)); call
the result I_2. Then for every t and both axes

    dtheta := |Psi(theta, rho sigma, n') - Psi(theta, sigma, n)| <= |delta| [ sin a_> ( |delta| H* + (X_i/2) H_x ) + (1/2) sin^2 a_> I_2 ].

Position mismatch at the exit of prism i. Writing s t_1 = THK t_1 + h with
h = m t_1 (THK t_1 + p)/(1 - m t_1), the difference of the two machines'
positions at the next entry plane is

    p_i' - p_i = Delta_i (tan theta'_b - tan theta'_a) + THK (t_1,b - t_1,a) + (h_b - h_a) - (s_b tan theta'_b - s_a tan theta'_a).

The second term is the plate displacement; all other terms are O(wedge x
delta). With dt_1 := |delta| sup |d_nu pi| (sup over |theta| <= s_i^u, nu in
[n_<, n_>]; d_nu pi = -nu sin theta (nu^2 - sin^2 theta)^(-3/2)), dm :=
|rho - 1| sin a / cos^3 a_> (the change of tan phi), M_o = tan a_>,

    |ds|   <= (P_{i-1} + THK tan u) dm / (D^-)^2 + S M_o dt_1 / D^-
    |dh|   <= tan u (THK tan u + P_{i-1}) dm / (D^-)^2 + M_o (2 THK tan u + P_{i-1} + THK M_o tan^2 u) dt_1 / (D^-)^2
    E      := Delta_i Q_{i+1} dtheta + |dh| + |ds| T_{i+1} + S Q_{i+1} dtheta        >= |all terms except the plate displacement|.

Beam compensation. F is exactly affine in the beam position with slope
prod_{k=1}^3 A_k(t) (the position gains do not depend on positions), and F
= (prod_{k>i} A_k) p_i + R(theta_i, t) exactly downstream of prism i. So

    F_b - F_a = (prod_{k>i} A_k)[ THK (Dt_1(theta_in(t)) - Dt_1(beta)) + C (1 - prod_{k<=i} A_k) + E-terms ] + (dF/dtheta_i)(theta_i,b - theta_i,a),

with Dt_1(theta) = pi(theta, n') - pi(theta, n) and C = THK Dt_1(beta) the
compensating shift (|C| <= THK |delta| sup |d_nu pi| at theta = beta_max).
|Dt_1(theta_in) - Dt_1(beta)| <= Dev_up,i |delta| sup |d_theta d_nu pi| with
Dev_up,i = sum_{k<i} dev_k^u the upstream deflection budget and
d_theta d_nu pi = -nu cos theta (nu^2 + 2 sin^2 theta)(nu^2 - sin^2
theta)^(-5/2). |1 - prod_{k<=i} A_k| <= prod_{k<i} A_hat_k A_hat_i^own - 1
where A_hat_i^own uses the traded prism's own wedge, so this term is second
order in that wedge (both m_i and tan theta' - tan theta_1 are first order).

Record bound and condition.

    R_THIN,i := Acal_i [ THK |delta| Dev_up,i sup|d_theta d_nu pi| + |C| (prod_{k<i} A_hat_k A_hat_i^own - 1) + E ] + Gcal_i dtheta,
    THIN_i:  R_THIN,i(2 tau+) <= 2 eta   and b admissible (n', ax_i', bm_px', bm_py' inside the box).

Then n_i is not recoverable to tau. Class form: a_THIN is the largest a_min
for which THIN holds with the flattest prism at its worst position (the
bound is monotone increasing in the wedge; found by bisection on the closed
form). Position matters: for prism 1 Dev_up = 0 and the compensation is
exact up to the second-order gain term; for prisms 2 and 3 the term
THK |delta| Dev_up sup|d_theta d_nu pi| has no wedge factor and is of order
6e-3 x Dev_up, so THIN at those positions is empty unless the upstream
wedges are below about half a degree. That is a finding about the model: the
index of a downstream flat plate is visible through the oscillating lateral
displacement produced by the upstream deflection. A richer trade that
rescales the upstream wedges would remove this term to first order; it is
not part of this map.

### 5.7 Exact strata (item 5)

Zero wedge. ax_i = 0 gives u_i = w_i = 0 at every t, so the record is
independent of N_i and ay_i: an exact two-dimensional fiber, the only exact
in-box ambiguity of the model, and the limit a_min -> 0 of INV. No campaign
truth has ax_i = 0 exactly (section 8).

Zero speed. N_i = 0 makes prism i static with tilt (u, w) = (cos ay_i, sin
ay_i) tan ax_i, which determines (ax_i, ay_i) uniquely inside the box (the
twin -ax_i, ay_i + 180 leaves the box). There is no exact fiber; the
neighbourhood statement is SIGN (5.4). The generator clamps |N_i| >= 0.15, so
no campaign truth has N_i = 0.

Exactly equal speed magnitudes. |N_i| = |N_j| (3,048 of the 18,402 failures,
from the clamp at 0.15) carries no exact ambiguity in this model: the
paraxial co-rotating family (only the vector sum of the two deflections is
observed) and the paraxial counter-rotating swap are broken by the lever-arm
difference, by the position dependence through the tilted exit faces, and
by the nonlinearity of refraction. Lisa's C4 measured the resulting
near-degeneracy (weakest singular values shrink 2 to 10 times, no exact
zero). This map does not bound that near-ambiguity; PAIR is empty at g = 0.

## 6. TIR and grazing exclusion (item 6): a declared assumption of the class

From `core.py`: at an interface with tilt phi and incoming angle theta, cy =
Nh2 Si0 - Nh0 Si2 = -(cos phi sin theta + sin phi cos theta) = -sin(theta +
phi), and sq = 1 - nr^2 sin^2(theta + phi) with nr = n_in/n_out. Total
internal reflection is sq < 0, possible only at the glass-to-air exit faces
(nr = n > 1): n |sin iota| > 1. `core.py` clamps sq to 0 and continues the
trace with sf = (nr Nh2 cy, -nr Nh0 cy), the tangential component alone; it
does not return a gap or mark the sample, so beyond the critical angle its
output is not the physical model. `fmodel.py` refuses instead (MarginError)
and proves a violation when the certified upper bound of sq is negative.

Lemma 4.1 gives the exact worst case over all rotation phases: the machine
is TIR-free at every sample time and every phase if and only if margin_i > 0
for all three prisms in both axes, with the chain of section 4.1 (this is
Lisa's C1, re-derived; the "only if" uses that |phi_i| = a_i and the extreme
internal angle are attained simultaneously at some phase, phases being free
in the class). The forward condition sf2 = cos(theta_r - phi) > 0 and the
grazing condition 1 - m tan theta_1 > 0 follow from a positive margin
(|theta_r - phi| < pi/2 - a_i + a_i and tan a tan u < 1, section 4.1).

Uniform corner. With n_i = 1.8 for all prisms, beam angle 25 degrees and all
wedges equal to a, the margin of the third prism crosses zero at a =
9.30 degrees (bisection on the closed form, reproduced in the script's
constants table), so every machine of the box with all |ax_i| <= 9.30
degrees is TIR-free; with the beam on axis the limit is 16.7 degrees. These
reproduce Lisa's section C1 numbers.

Declaration. The class C requires m_TIR > 0. Machines with m_TIR <= 0 are
outside the physical scope of the independent-axis model as coded (the clamp
makes them non-differentiable and nonphysical), not "impossible" in the
two-point sense. The two-point families above are stated only on m_TIR > 0
and their constants diverge as m_TIR -> 0 (kappa* -> 0), so the map never
flags a machine near the TIR edge through an ambiguity inequality. The 2,643
interval-proved sample violations in the September classification are all
TIR violations (condition 'tir' in every record) and every one of them has
m_TIR < 0 (section 8). Conversely 258 of the 15,759 admissible failures have
m_TIR < 0: TIR is reachable at some phase but was not hit at any of the 1,600
samples; they are outside the class even though their records are physical.

## 7. Constants

All thresholds below are for tau = 1e-3, T = 80 s. Gains are in record length units per radian (W), per unit index (G_n), per length (d_W, gap, bm_p), per degree (beam angle). The class margins are the declared (m_TIR, a_max, beta_max); the glass, gap, working distance and beam position are at their box extremes.

### 7.1 Uniform gains and thresholds on a grid of class margins

| m_TIR | a_max | beta_max | kappa* | s_4 (deg) | W_1^phi | W_2^phi | W_3^phi | G_n (1,2,3) | dF/dd_W | dF/dgap | dF/dbm_p | a_INV (deg) at 1e-5 | a_PHASE (deg) at 1e-5 | a_SPEED (deg) at 1e-5 | g_PAIR (Hz) at 1e-5 | nu_SIGN (Hz) at 1e-5 | a_PHASE (deg) at 1e-7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 10 | 0.171 | 36.04 | 1.136e+05 | 1.891e+04 | 3032 | 2.45e+03, 415, 69.1 | 0.728 | 0.733 | 1.03 | 1e-08 | 0.00029 | 2e-08 | 2e-11 | 5e-12 | 2.9e-06 |
| 2 | 2 | 10 | 0.241 | 36.04 | 3.858e+04 | 9077 | 2051 | 872, 208, 49.1 | 0.728 | 0.733 | 1.03 | 3e-08 | 0.00085 | 5.9e-08 | 5.9e-11 | 1.5e-11 | 8.5e-06 |
| 5 | 2 | 10 | 0.383 | 36.04 | 8968 | 3325 | 1181 | 223, 84.2, 31.4 | 0.728 | 0.733 | 1.03 | 1.3e-07 | 0.0037 | 2.5e-07 | 2.5e-10 | 6.4e-11 | 3.7e-05 |
| 10 | 2 | 10 | 0.542 | 36.04 | 2880 | 1497 | 744.9 | 80.9, 42.9, 22.5 | 0.728 | 0.733 | 1.03 | 4e-07 | 0.011 | 7.9e-07 | 7.9e-10 | 2e-10 | 0.00011 |
| 20 | 2 | 10 | 0.755 | 36.04 | 916.9 | 652.8 | 448 | 31.2, 22.8, 16.4 | 0.728 | 0.733 | 1.03 | 1.2e-06 | 0.036 | 2.5e-06 | 2.5e-09 | 6.2e-10 | 0.00036 |
| 1 | 2 | 25 | 0.171 | 80.18 | 3.698e+06 | 5.551e+05 | 6.906e+04 | 8.38e+04, 1.35e+04, 2.03e+03 | 5.78 | 3.55 | 1.38 | 3.1e-10 | 8.9e-06 | 6.2e-10 | 6.2e-13 | 1.5e-13 | 8.9e-08 |
| 2 | 2 | 25 | 0.241 | 76.03 | 6.241e+05 | 1.327e+05 | 2.347e+04 | 1.48e+04, 3.38e+03, 721 | 4.02 | 3.36 | 1.31 | 1.8e-09 | 5.3e-05 | 3.7e-09 | 3.7e-12 | 9.1e-13 | 5.3e-07 |
| 5 | 2 | 25 | 0.383 | 67.49 | 5.786e+04 | 1.951e+04 | 5527 | 1.51e+03, 546, 187 | 2.41 | 3.2 | 1.25 | 2e-08 | 0.00057 | 3.9e-08 | 3.9e-11 | 9.9e-12 | 5.7e-06 |
| 10 | 2 | 25 | 0.542 | 57.2 | 8892 | 4238 | 1761 | 262, 134, 66.1 | 1.55 | 2.53 | 1.15 | 1.3e-07 | 0.0037 | 2.6e-07 | 2.6e-10 | 6.4e-11 | 3.7e-05 |
| 20 | 2 | 25 | 0.755 | 40.96 | 1314 | 849.5 | 530.9 | 47.3, 33.8, 22.3 | 0.868 | 1.7 | 1.06 | 8.7e-07 | 0.025 | 1.7e-06 | 1.7e-09 | 4.3e-10 | 0.00025 |
| 1 | 5 | 10 | 0.171 | 53.2 | 2.165e+05 | 3.579e+04 | 5592 | 1.17e+04, 1.97e+03, 325 | 1.34 | 1.06 | 1.19 | 5.3e-09 | 0.00015 | 1.1e-08 | 4.2e-12 | 1.1e-12 | 1.5e-06 |
| 2 | 5 | 10 | 0.241 | 53.2 | 7.335e+04 | 1.715e+04 | 3791 | 4.14e+03, 989, 230 | 1.34 | 1.06 | 1.19 | 1.6e-08 | 0.00045 | 3.1e-08 | 1.2e-11 | 3.1e-12 | 4.5e-06 |
| 5 | 5 | 10 | 0.383 | 53.2 | 1.695e+04 | 6262 | 2192 | 1.05e+03, 397, 146 | 1.34 | 1.06 | 1.19 | 6.8e-08 | 0.0019 | 1.3e-07 | 5.4e-11 | 1.3e-11 | 1.9e-05 |
| 10 | 5 | 10 | 0.542 | 53.2 | 5405 | 2808 | 1390 | 378, 201, 104 | 1.34 | 1.06 | 1.19 | 2.1e-07 | 0.0061 | 4.2e-07 | 1.7e-10 | 4.2e-11 | 6.1e-05 |
| 20 | 5 | 10 | 0.755 | 40.96 | 1107 | 785.6 | 523 | 93.4, 67.9, 48.1 | 0.868 | 0.988 | 1.11 | 1e-06 | 0.03 | 2.1e-06 | 8.3e-10 | 2.1e-10 | 0.0003 |
| 1 | 5 | 25 | 0.171 | 80.18 | 4.589e+06 | 6.712e+05 | 7.46e+04 | 2.6e+05, 4.19e+04, 6.06e+03 | 5.78 | 12.1 | 2.84 | 2.5e-10 | 7.2e-06 | 5e-10 | 2e-13 | 5e-14 | 7.2e-08 |
| 2 | 5 | 25 | 0.241 | 76.03 | 7.473e+05 | 1.548e+05 | 2.499e+04 | 4.42e+04, 1.01e+04, 2.08e+03 | 4.02 | 7.95 | 2.28 | 1.5e-09 | 4.4e-05 | 3.1e-09 | 1.2e-12 | 3.1e-13 | 4.4e-07 |
| 5 | 5 | 25 | 0.383 | 67.49 | 6.427e+04 | 2.113e+04 | 5794 | 4.18e+03, 1.51e+03, 498 | 2.41 | 4.73 | 1.81 | 1.8e-08 | 0.00051 | 3.5e-08 | 1.4e-11 | 3.6e-12 | 5.1e-06 |
| 10 | 5 | 25 | 0.542 | 57.2 | 9450 | 4384 | 1818 | 693, 354, 165 | 1.55 | 3.03 | 1.44 | 1.2e-07 | 0.0035 | 2.4e-07 | 9.7e-11 | 2.4e-11 | 3.5e-05 |
| 20 | 5 | 25 | 0.755 | 40.96 | 1383 | 873.3 | 541.5 | 123, 86.2, 53.9 | 0.868 | 1.88 | 1.17 | 8.3e-07 | 0.024 | 1.6e-06 | 6.6e-10 | 1.7e-10 | 0.00024 |
| 1 | 10 | 10 | 0.171 | 80.18 | 3.071e+06 | 4.992e+05 | 7.082e+04 | 3.3e+05, 5.58e+04, 9.07e+03 | 5.78 | 3.58 | 2.9 | 3.7e-10 | 1.1e-05 | 7.4e-10 | 1.5e-13 | 3.7e-14 | 1.1e-07 |
| 2 | 10 | 10 | 0.241 | 76.03 | 5.182e+05 | 1.192e+05 | 2.4e+04 | 5.83e+04, 1.39e+04, 3.2e+03 | 4.02 | 3.03 | 2.46 | 2.2e-09 | 6.3e-05 | 4.4e-09 | 8.8e-13 | 2.2e-13 | 6.3e-07 |
| 5 | 10 | 10 | 0.383 | 67.49 | 4.795e+04 | 1.745e+04 | 5589 | 5.93e+03, 2.24e+03, 813 | 2.41 | 2.53 | 2.05 | 2.4e-08 | 0.00068 | 4.8e-08 | 9.6e-12 | 2.4e-12 | 6.8e-06 |
| 10 | 10 | 10 | 0.542 | 57.2 | 7818 | 4001 | 1796 | 1.09e+03, 578, 294 | 1.55 | 2.11 | 1.71 | 1.5e-07 | 0.0042 | 2.9e-07 | 5.9e-11 | 1.5e-11 | 4.2e-05 |
| 20 | 10 | 10 | 0.755 | 40.96 | 1271 | 886.7 | 544.8 | 213, 154, 106 | 0.868 | 1.5 | 1.31 | 9e-07 | 0.026 | 1.8e-06 | 3.6e-10 | 9e-11 | 0.00026 |
| 1 | 10 | 25 | 0.171 | 80.18 | 5.656e+06 | 7.756e+05 | 8.569e+04 | 6.37e+05, 1.03e+05, 1.39e+04 | 5.78 | 21.9 | 7.42 | 2e-10 | 5.8e-06 | 4e-10 | 8.1e-14 | 2e-14 | 5.8e-08 |
| 2 | 10 | 25 | 0.241 | 76.03 | 8.998e+05 | 1.748e+05 | 2.811e+04 | 1.06e+05, 2.42e+04, 4.64e+03 | 4.02 | 13.7 | 5.27 | 1.3e-09 | 3.6e-05 | 2.5e-09 | 5.1e-13 | 1.3e-13 | 3.6e-07 |
| 5 | 10 | 25 | 0.383 | 67.49 | 7.614e+04 | 2.348e+04 | 6442 | 9.87e+03, 3.56e+03, 1.09e+03 | 2.41 | 7.66 | 3.58 | 1.5e-08 | 0.00043 | 3e-08 | 6e-12 | 1.5e-12 | 4.3e-06 |
| 10 | 10 | 25 | 0.542 | 57.2 | 1.107e+04 | 4801 | 1981 | 1.61e+03, 821, 352 | 1.55 | 4.36 | 2.29 | 1e-07 | 0.003 | 2.1e-07 | 4.1e-11 | 1e-11 | 3e-05 |
| 20 | 10 | 25 | 0.755 | 40.96 | 1463 | 918.3 | 560.6 | 258, 178, 109 | 0.868 | 2.06 | 1.39 | 7.8e-07 | 0.022 | 1.6e-06 | 3.1e-10 | 7.8e-11 | 0.00022 |
| 1 | 18 | 10 | 0.171 | 80.18 | 6.295e+06 | 9.734e+05 | 1.062e+05 | 1.2e+06, 2.03e+05, 3.08e+04 | 5.78 | 37 | 19.1 | 1.8e-10 | 5.2e-06 | 3.6e-10 | 4.1e-14 | 1e-14 | 5.2e-08 |
| 2 | 18 | 10 | 0.241 | 76.03 | 9.594e+05 | 2.1e+05 | 3.332e+04 | 1.92e+05, 4.59e+04, 9.86e+03 | 4.02 | 21 | 12 | 1.2e-09 | 3.4e-05 | 2.4e-09 | 2.7e-13 | 6.7e-14 | 3.4e-07 |
| 5 | 18 | 10 | 0.383 | 67.49 | 7.776e+04 | 2.694e+04 | 7284 | 1.71e+04, 6.44e+03, 2.21e+03 | 2.41 | 10.1 | 6.79 | 1.5e-08 | 0.00042 | 2.9e-08 | 3.3e-12 | 8.3e-13 | 4.2e-06 |
| 10 | 18 | 10 | 0.542 | 57.2 | 1.086e+04 | 5283 | 2151 | 2.69e+03, 1.42e+03, 678 | 1.55 | 4.72 | 3.62 | 1.1e-07 | 0.003 | 2.1e-07 | 2.4e-11 | 5.9e-12 | 3e-05 |
| 20 | 18 | 10 | 0.755 | 40.96 | 1451 | 972.5 | 583.8 | 432, 310, 200 | 0.868 | 1.94 | 1.75 | 7.9e-07 | 0.023 | 1.6e-06 | 1.8e-10 | 4.4e-11 | 0.00023 |
| 1 | 18 | 25 | 0.171 | 80.18 | 1.312e+07 | 1.525e+06 | 1.656e+05 | 2.63e+06, 4.24e+05, 4.78e+04 | 5.78 | 89.5 | 46 | 8.7e-11 | 2.5e-06 | 1.7e-10 | 2e-14 | 4.9e-15 | 2.5e-08 |
| 2 | 18 | 25 | 0.241 | 76.03 | 1.757e+06 | 2.966e+05 | 4.71e+04 | 3.68e+05, 8.4e+04, 1.39e+04 | 4.02 | 46.2 | 25.7 | 6.5e-10 | 1.9e-05 | 1.3e-09 | 1.5e-13 | 3.7e-14 | 1.9e-07 |
| 5 | 18 | 25 | 0.383 | 67.49 | 1.213e+05 | 3.423e+04 | 9320 | 2.79e+04, 1.01e+04, 2.78e+03 | 2.41 | 18.9 | 12.2 | 9.4e-09 | 0.00027 | 1.9e-08 | 2.1e-12 | 5.3e-13 | 2.7e-06 |
| 10 | 18 | 25 | 0.542 | 57.2 | 1.445e+04 | 6058 | 2442 | 3.75e+03, 1.89e+03, 760 | 1.55 | 7.16 | 4.89 | 7.9e-08 | 0.0023 | 1.6e-07 | 1.8e-11 | 4.5e-12 | 2.3e-05 |
| 20 | 18 | 25 | 0.755 | 40.96 | 1648 | 1024 | 605.6 | 515, 352, 207 | 0.868 | 2.41 | 1.88 | 7e-07 | 0.02 | 1.4e-06 | 1.6e-10 | 3.9e-11 | 0.0002 |

### 7.2 THIN threshold a_THIN (degrees) for the flattest prism by position

Probe machine: the other two wedges at a_max, glass of the traded prism n as listed (the other two 1.5), beam angles at beta_max, d_W = 200, gap = 15. Zero means no wedge is flagged at that position.

| position | n | m_TIR | a_max | beta_max | a_THIN at eta=1e-5 | a_THIN at eta=1e-7 |
|---|---|---|---|---|---|---|
| 1 | 1.3 | 2 | 2 | 10 | 0.00275 | 8.86e-05 |
| 1 | 1.3 | 2 | 2 | 25 | 0.000235 | 2.9e-06 |
| 1 | 1.3 | 2 | 5 | 10 | 0.00172 | 5.01e-05 |
| 1 | 1.3 | 2 | 5 | 25 | 0.000196 | 2.39e-06 |
| 1 | 1.3 | 2 | 10 | 10 | 0.000452 | 8.05e-06 |
| 1 | 1.3 | 2 | 10 | 25 | 0.000159 | 1.9e-06 |
| 1 | 1.3 | 5 | 2 | 10 | 0.0104 | 0.000187 |
| 1 | 1.3 | 5 | 2 | 25 | 0.00141 | 1.61e-05 |
| 1 | 1.3 | 5 | 5 | 10 | 0.00645 | 0.000111 |
| 1 | 1.3 | 5 | 5 | 25 | 0.00122 | 1.37e-05 |
| 1 | 1.3 | 5 | 10 | 10 | 0.00288 | 4.23e-05 |
| 1 | 1.3 | 5 | 10 | 25 | 0.000915 | 1e-05 |
| 1 | 1.3 | 10 | 2 | 10 | 0.0221 | 0.00028 |
| 1 | 1.3 | 10 | 2 | 25 | 0.00454 | 4.84e-05 |
| 1 | 1.3 | 10 | 5 | 10 | 0.014 | 0.000177 |
| 1 | 1.3 | 10 | 5 | 25 | 0.00391 | 4.14e-05 |
| 1 | 1.3 | 10 | 10 | 10 | 0.00936 | 0.000114 |
| 1 | 1.3 | 10 | 10 | 25 | 0.00277 | 2.88e-05 |
| 1 | 1.3 | 20 | 2 | 10 | 0.0344 | 0.000368 |
| 1 | 1.3 | 20 | 2 | 25 | 0.00975 | 9.91e-05 |
| 1 | 1.3 | 20 | 5 | 10 | 0.0284 | 0.000306 |
| 1 | 1.3 | 20 | 5 | 25 | 0.00854 | 8.67e-05 |
| 1 | 1.3 | 20 | 10 | 10 | 0.0218 | 0.000233 |
| 1 | 1.3 | 20 | 10 | 25 | 0.00738 | 7.48e-05 |
| 1 | 1.5 | 2 | 2 | 10 | 0.00245 | 0.000114 |
| 1 | 1.5 | 2 | 2 | 25 | 0.000228 | 3.11e-06 |
| 1 | 1.5 | 2 | 5 | 10 | 0.00155 | 6.53e-05 |
| 1 | 1.5 | 2 | 5 | 25 | 0.000192 | 2.58e-06 |
| 1 | 1.5 | 2 | 10 | 10 | 0.000442 | 1.11e-05 |
| 1 | 1.5 | 2 | 10 | 25 | 0.000157 | 2.08e-06 |
| 1 | 1.5 | 5 | 2 | 10 | 0.0102 | 0.000267 |
| 1 | 1.5 | 5 | 2 | 25 | 0.00145 | 1.79e-05 |
| 1 | 1.5 | 5 | 5 | 10 | 0.00645 | 0.000157 |
| 1 | 1.5 | 5 | 5 | 25 | 0.00127 | 1.55e-05 |
| 1 | 1.5 | 5 | 10 | 10 | 0.00302 | 6.04e-05 |
| 1 | 1.5 | 5 | 10 | 25 | 0.000999 | 1.19e-05 |
| 1 | 1.5 | 10 | 2 | 10 | 0.0254 | 0.00042 |
| 1 | 1.5 | 10 | 2 | 25 | 0.00519 | 5.88e-05 |
| 1 | 1.5 | 10 | 5 | 10 | 0.0161 | 0.000261 |
| 1 | 1.5 | 10 | 5 | 25 | 0.00458 | 5.15e-05 |
| 1 | 1.5 | 10 | 10 | 10 | 0.011 | 0.00017 |
| 1 | 1.5 | 10 | 10 | 25 | 0.00343 | 3.75e-05 |
| 1 | 1.5 | 20 | 2 | 10 | 0.0471 | 0.000567 |
| 1 | 1.5 | 20 | 2 | 25 | 0.0132 | 0.000138 |
| 1 | 1.5 | 20 | 5 | 10 | 0.0387 | 0.000471 |
| 1 | 1.5 | 20 | 5 | 25 | 0.0117 | 0.000122 |
| 1 | 1.5 | 20 | 10 | 10 | 0.0302 | 0.000363 |
| 1 | 1.5 | 20 | 10 | 25 | 0.0102 | 0.000106 |
| 1 | 1.8 | 2 | 2 | 10 | 0.00204 | 0.000124 |
| 1 | 1.8 | 2 | 2 | 25 | 0.000209 | 3.31e-06 |
| 1 | 1.8 | 2 | 5 | 10 | 0.0013 | 7.29e-05 |
| 1 | 1.8 | 2 | 5 | 25 | 0.000177 | 2.75e-06 |
| 1 | 1.8 | 2 | 10 | 10 | 0.000388 | 1.37e-05 |
| 1 | 1.8 | 2 | 10 | 25 | 0.000146 | 2.24e-06 |
| 1 | 1.8 | 5 | 2 | 10 | 0.00904 | 0.000341 |
| 1 | 1.8 | 5 | 2 | 25 | 0.0014 | 1.95e-05 |
| 1 | 1.8 | 5 | 5 | 10 | 0.00574 | 0.000201 |
| 1 | 1.8 | 5 | 5 | 25 | 0.00123 | 1.71e-05 |
| 1 | 1.8 | 5 | 10 | 10 | 0.00277 | 7.82e-05 |
| 1 | 1.8 | 5 | 10 | 25 | 0.000998 | 1.35e-05 |
| 1 | 1.8 | 10 | 2 | 10 | 0.0249 | 0.000579 |
| 1 | 1.8 | 10 | 2 | 25 | 0.00543 | 6.82e-05 |
| 1 | 1.8 | 10 | 5 | 10 | 0.0158 | 0.000355 |
| 1 | 1.8 | 10 | 5 | 25 | 0.00488 | 6.08e-05 |
| 1 | 1.8 | 10 | 10 | 10 | 0.011 | 0.000234 |
| 1 | 1.8 | 10 | 10 | 25 | 0.00382 | 4.6e-05 |
| 1 | 1.8 | 20 | 2 | 10 | 0.0543 | 0.000818 |
| 1 | 1.8 | 20 | 2 | 25 | 0.0162 | 0.000179 |
| 1 | 1.8 | 20 | 5 | 10 | 0.0444 | 0.00068 |
| 1 | 1.8 | 20 | 5 | 25 | 0.0145 | 0.000161 |
| 1 | 1.8 | 20 | 10 | 10 | 0.035 | 0.000529 |
| 1 | 1.8 | 20 | 10 | 25 | 0.0129 | 0.000142 |
| 2 | 1.3 | 2 | 2 | 10 | 0 | 0 |
| 2 | 1.3 | 2 | 2 | 25 | 0 | 0 |
| 2 | 1.3 | 2 | 5 | 10 | 0 | 0 |
| 2 | 1.3 | 2 | 5 | 25 | 0 | 0 |
| 2 | 1.3 | 2 | 10 | 10 | 0 | 0 |
| 2 | 1.3 | 2 | 10 | 25 | 0 | 0 |
| 2 | 1.3 | 5 | 2 | 10 | 0 | 0 |
| 2 | 1.3 | 5 | 2 | 25 | 0 | 0 |
| 2 | 1.3 | 5 | 5 | 10 | 0 | 0 |
| 2 | 1.3 | 5 | 5 | 25 | 0 | 0 |
| 2 | 1.3 | 5 | 10 | 10 | 0 | 0 |
| 2 | 1.3 | 5 | 10 | 25 | 0 | 0 |
| 2 | 1.3 | 10 | 2 | 10 | 0 | 0 |
| 2 | 1.3 | 10 | 2 | 25 | 0 | 0 |
| 2 | 1.3 | 10 | 5 | 10 | 0 | 0 |
| 2 | 1.3 | 10 | 5 | 25 | 0 | 0 |
| 2 | 1.3 | 10 | 10 | 10 | 0 | 0 |
| 2 | 1.3 | 10 | 10 | 25 | 0 | 0 |
| 2 | 1.3 | 20 | 2 | 10 | 0 | 0 |
| 2 | 1.3 | 20 | 2 | 25 | 0 | 0 |
| 2 | 1.3 | 20 | 5 | 10 | 0 | 0 |
| 2 | 1.3 | 20 | 5 | 25 | 0 | 0 |
| 2 | 1.3 | 20 | 10 | 10 | 0 | 0 |
| 2 | 1.3 | 20 | 10 | 25 | 0 | 0 |
| 2 | 1.5 | 2 | 2 | 10 | 0 | 0 |
| 2 | 1.5 | 2 | 2 | 25 | 0 | 0 |
| 2 | 1.5 | 2 | 5 | 10 | 0 | 0 |
| 2 | 1.5 | 2 | 5 | 25 | 0 | 0 |
| 2 | 1.5 | 2 | 10 | 10 | 0 | 0 |
| 2 | 1.5 | 2 | 10 | 25 | 0 | 0 |
| 2 | 1.5 | 5 | 2 | 10 | 0 | 0 |
| 2 | 1.5 | 5 | 2 | 25 | 0 | 0 |
| 2 | 1.5 | 5 | 5 | 10 | 0 | 0 |
| 2 | 1.5 | 5 | 5 | 25 | 0 | 0 |
| 2 | 1.5 | 5 | 10 | 10 | 0 | 0 |
| 2 | 1.5 | 5 | 10 | 25 | 0 | 0 |
| 2 | 1.5 | 10 | 2 | 10 | 0 | 0 |
| 2 | 1.5 | 10 | 2 | 25 | 0 | 0 |
| 2 | 1.5 | 10 | 5 | 10 | 0 | 0 |
| 2 | 1.5 | 10 | 5 | 25 | 0 | 0 |
| 2 | 1.5 | 10 | 10 | 10 | 0 | 0 |
| 2 | 1.5 | 10 | 10 | 25 | 0 | 0 |
| 2 | 1.5 | 20 | 2 | 10 | 0 | 0 |
| 2 | 1.5 | 20 | 2 | 25 | 0 | 0 |
| 2 | 1.5 | 20 | 5 | 10 | 0 | 0 |
| 2 | 1.5 | 20 | 5 | 25 | 0 | 0 |
| 2 | 1.5 | 20 | 10 | 10 | 0 | 0 |
| 2 | 1.5 | 20 | 10 | 25 | 0 | 0 |
| 2 | 1.8 | 2 | 2 | 10 | 0 | 0 |
| 2 | 1.8 | 2 | 2 | 25 | 0 | 0 |
| 2 | 1.8 | 2 | 5 | 10 | 0 | 0 |
| 2 | 1.8 | 2 | 5 | 25 | 0 | 0 |
| 2 | 1.8 | 2 | 10 | 10 | 0 | 0 |
| 2 | 1.8 | 2 | 10 | 25 | 0 | 0 |
| 2 | 1.8 | 5 | 2 | 10 | 0 | 0 |
| 2 | 1.8 | 5 | 2 | 25 | 0 | 0 |
| 2 | 1.8 | 5 | 5 | 10 | 0 | 0 |
| 2 | 1.8 | 5 | 5 | 25 | 0 | 0 |
| 2 | 1.8 | 5 | 10 | 10 | 0 | 0 |
| 2 | 1.8 | 5 | 10 | 25 | 0 | 0 |
| 2 | 1.8 | 10 | 2 | 10 | 0 | 0 |
| 2 | 1.8 | 10 | 2 | 25 | 0 | 0 |
| 2 | 1.8 | 10 | 5 | 10 | 0 | 0 |
| 2 | 1.8 | 10 | 5 | 25 | 0 | 0 |
| 2 | 1.8 | 10 | 10 | 10 | 0 | 0 |
| 2 | 1.8 | 10 | 10 | 25 | 0 | 0 |
| 2 | 1.8 | 20 | 2 | 10 | 0 | 0 |
| 2 | 1.8 | 20 | 2 | 25 | 0 | 0 |
| 2 | 1.8 | 20 | 5 | 10 | 0 | 0 |
| 2 | 1.8 | 20 | 5 | 25 | 0 | 0 |
| 2 | 1.8 | 20 | 10 | 10 | 0 | 0 |
| 2 | 1.8 | 20 | 10 | 25 | 0 | 0 |
| 3 | 1.3 | 2 | 2 | 10 | 0 | 0 |
| 3 | 1.3 | 2 | 2 | 25 | 0 | 0 |
| 3 | 1.3 | 2 | 5 | 10 | 0 | 0 |
| 3 | 1.3 | 2 | 5 | 25 | 0 | 0 |
| 3 | 1.3 | 2 | 10 | 10 | 0 | 0 |
| 3 | 1.3 | 2 | 10 | 25 | 0 | 0 |
| 3 | 1.3 | 5 | 2 | 10 | 0 | 0 |
| 3 | 1.3 | 5 | 2 | 25 | 0 | 0 |
| 3 | 1.3 | 5 | 5 | 10 | 0 | 0 |
| 3 | 1.3 | 5 | 5 | 25 | 0 | 0 |
| 3 | 1.3 | 5 | 10 | 10 | 0 | 0 |
| 3 | 1.3 | 5 | 10 | 25 | 0 | 0 |
| 3 | 1.3 | 10 | 2 | 10 | 0 | 0 |
| 3 | 1.3 | 10 | 2 | 25 | 0 | 0 |
| 3 | 1.3 | 10 | 5 | 10 | 0 | 0 |
| 3 | 1.3 | 10 | 5 | 25 | 0 | 0 |
| 3 | 1.3 | 10 | 10 | 10 | 0 | 0 |
| 3 | 1.3 | 10 | 10 | 25 | 0 | 0 |
| 3 | 1.3 | 20 | 2 | 10 | 0 | 0 |
| 3 | 1.3 | 20 | 2 | 25 | 0 | 0 |
| 3 | 1.3 | 20 | 5 | 10 | 0 | 0 |
| 3 | 1.3 | 20 | 5 | 25 | 0 | 0 |
| 3 | 1.3 | 20 | 10 | 10 | 0 | 0 |
| 3 | 1.3 | 20 | 10 | 25 | 0 | 0 |
| 3 | 1.5 | 2 | 2 | 10 | 0 | 0 |
| 3 | 1.5 | 2 | 2 | 25 | 0 | 0 |
| 3 | 1.5 | 2 | 5 | 10 | 0 | 0 |
| 3 | 1.5 | 2 | 5 | 25 | 0 | 0 |
| 3 | 1.5 | 2 | 10 | 10 | 0 | 0 |
| 3 | 1.5 | 2 | 10 | 25 | 0 | 0 |
| 3 | 1.5 | 5 | 2 | 10 | 0 | 0 |
| 3 | 1.5 | 5 | 2 | 25 | 0 | 0 |
| 3 | 1.5 | 5 | 5 | 10 | 0 | 0 |
| 3 | 1.5 | 5 | 5 | 25 | 0 | 0 |
| 3 | 1.5 | 5 | 10 | 10 | 0 | 0 |
| 3 | 1.5 | 5 | 10 | 25 | 0 | 0 |
| 3 | 1.5 | 10 | 2 | 10 | 0 | 0 |
| 3 | 1.5 | 10 | 2 | 25 | 0 | 0 |
| 3 | 1.5 | 10 | 5 | 10 | 0 | 0 |
| 3 | 1.5 | 10 | 5 | 25 | 0 | 0 |
| 3 | 1.5 | 10 | 10 | 10 | 0 | 0 |
| 3 | 1.5 | 10 | 10 | 25 | 0 | 0 |
| 3 | 1.5 | 20 | 2 | 10 | 0 | 0 |
| 3 | 1.5 | 20 | 2 | 25 | 0 | 0 |
| 3 | 1.5 | 20 | 5 | 10 | 0 | 0 |
| 3 | 1.5 | 20 | 5 | 25 | 0 | 0 |
| 3 | 1.5 | 20 | 10 | 10 | 0 | 0 |
| 3 | 1.5 | 20 | 10 | 25 | 0 | 0 |
| 3 | 1.8 | 2 | 2 | 10 | 0 | 0 |
| 3 | 1.8 | 2 | 2 | 25 | 0 | 0 |
| 3 | 1.8 | 2 | 5 | 10 | 0 | 0 |
| 3 | 1.8 | 2 | 5 | 25 | 0 | 0 |
| 3 | 1.8 | 2 | 10 | 10 | 0 | 0 |
| 3 | 1.8 | 2 | 10 | 25 | 0 | 0 |
| 3 | 1.8 | 5 | 2 | 10 | 0 | 0 |
| 3 | 1.8 | 5 | 2 | 25 | 0 | 0 |
| 3 | 1.8 | 5 | 5 | 10 | 0 | 0 |
| 3 | 1.8 | 5 | 5 | 25 | 0 | 0 |
| 3 | 1.8 | 5 | 10 | 10 | 0 | 0 |
| 3 | 1.8 | 5 | 10 | 25 | 0 | 0 |
| 3 | 1.8 | 10 | 2 | 10 | 0 | 0 |
| 3 | 1.8 | 10 | 2 | 25 | 0 | 0 |
| 3 | 1.8 | 10 | 5 | 10 | 0 | 0 |
| 3 | 1.8 | 10 | 5 | 25 | 0 | 0 |
| 3 | 1.8 | 10 | 10 | 10 | 0 | 0 |
| 3 | 1.8 | 10 | 10 | 25 | 0 | 0 |
| 3 | 1.8 | 20 | 2 | 10 | 0 | 0 |
| 3 | 1.8 | 20 | 2 | 25 | 0 | 0 |
| 3 | 1.8 | 20 | 5 | 10 | 0 | 0 |
| 3 | 1.8 | 20 | 5 | 25 | 0 | 0 |
| 3 | 1.8 | 20 | 10 | 10 | 0 | 0 |
| 3 | 1.8 | 20 | 10 | 25 | 0 | 0 |

## 8. Verification

All numbers from `experiments/results/analytic_map_2026_10_22/summary.json` (input hashes recorded there and in section 8.6).

### 8.1 Derivative bounds against the exact Jacobian

T = 10 s, 200 samples: 2000 random class machines (uniform draws from the box with one wedge scaled down in half the draws, TIR-free), 0 refused by a margin, violations of the gain table: 0. Minimum and median of bound / max_t |J| per coordinate:

| coordinate | N1 | N2 | N3 | ax1 | ax2 | ax3 | ay1 | ay2 | ay3 | ng1 | ng2 | ng3 | d_W | gap | bm_ax | bm_ay | bm_px | bm_py |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| min ratio | 2.9 | 2.2 | 1.95 | 2.69 | 2.17 | 1.89 | 2.78 | 2.16 | 1.89 | 1.73 | 1.76 | 1.6 | 1.34 | 1.51 | 1.7 | 1.71 | 1.01 | 1.01 |
| median ratio | 47.7 | 26.8 | 14.8 | 31.7 | 18.3 | 9.85 | 41.5 | 23.6 | 12.9 | 44.3 | 23.4 | 13.3 | 2.07 | 3.59 | 18.6 | 18.9 | 2.04 | 2.04 |

T = 80 s, 1600 samples: 200 random class machines (uniform draws from the box with one wedge scaled down in half the draws, TIR-free), 0 refused by a margin, violations of the gain table: 0. Minimum and median of bound / max_t |J| per coordinate:

| coordinate | N1 | N2 | N3 | ax1 | ax2 | ax3 | ay1 | ay2 | ay3 | ng1 | ng2 | ng3 | d_W | gap | bm_ax | bm_ay | bm_px | bm_py |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| min ratio | 3.07 | 3.41 | 3.01 | 3 | 3.22 | 2.77 | 3 | 3.36 | 2.8 | 3.16 | 2.27 | 1.87 | 1.42 | 1.57 | 2.56 | 2.53 | 1.02 | 1.02 |
| median ratio | 51.2 | 28.4 | 14.1 | 32.3 | 17.2 | 9.79 | 46.5 | 26.7 | 13.3 | 50.2 | 19.5 | 14.3 | 1.97 | 3.79 | 20.8 | 22.9 | 2.31 | 2.32 |

### 8.2 Witness record bounds against the actual record difference

Random class machines (half with one near-collision speed pair), every admissible witness of every family built and evaluated with `core.fast_forward` on 1600 samples over 80 s; ratio = closed-form bound / actual max |F_a - F_b|.

| family | witnesses | min ratio | median ratio | violations |
|---|---|---|---|---|
| INV | 2400 | 2.13 | 17.7 | 0 |
| PHASE | 2400 | 2.15 | 19.6 | 0 |
| SPEED | 1005 | 2.22 | 21.4 | 0 |
| SIGN | 2400 | 11.1 | 1.64e+04 | 0 |
| PAIR | 377 | 2.88 | 29.7 | 0 |
| THIN | 2397 | 2.32 | 236 | 0 |

### 8.3 TIR inequality against the interval-proved violations

Of the 2643 failures with an interval-proved sample violation (all of condition tir), 2643 have m_TIR <= 0. Of the 15759 admissible failures, 258 have m_TIR < 0 (TIR reachable at some phase, never hit at a sample); quantiles of m_TIR in degrees over the rest: 0: 0.00226, 0.01: 0.313, 0.1: 2.33, 0.5: 8.8, 0.9: 20.1, 1: 41.2.

### 8.4 Coverage of the 15,759 witnessed failures

| eta | form | flagged admissible | per family (INV, PHASE, SPEED, SIGN, PAIR, THIN) | flagged among stored-impossible at this eta | stored-impossible | flagged among unresolved |
|---|---|---|---|---|---|---|
| 1e-05 | pp | 946 of 15759 | 0, 904, 1, 0, 0, 312 | 925 | 6701 | 21 |
| 1e-05 | cls | 667 of 15759 | 0, 667, 0, 0, 0, 0 | 661 | 6701 | 6 |
| 1e-07 | pp | 32 of 15759 | 0, 28, 0, 0, 0, 15 | 10 | 200 | 22 |
| 1e-07 | cls | 18 of 15759 | 0, 18, 0, 0, 0, 0 | 7 | 200 | 11 |

Map threshold against the stored witness threshold eta*(case) (per-prism form): the map gives a finite threshold for 15501 of 15759 admissible failures; quantiles of eta_map / eta*: 0: 0.00956, 0.1: 3.9, 0.25: 21.1, 0.5: 143, 0.75: 528, 0.9: 1.49e+03, 1: 7.62e+07; fraction with ratio <= 1: 0.0211.
Class form: finite for 15501; quantiles 0: 0.0126, 0.1: 10.7, 0.25: 56.4, 0.5: 378, 0.75: 1.72e+03, 0.9: 7.16e+03, 1: 1.21e+12; fraction <= 1: 0.00626.

By flattest wedge (admissible failures, per-prism form at eta = 1e-5):

| a_min (deg) | admissible | flagged by the map | stored eta* <= 1e-5 |
|---|---|---|---|
| [0, 0.001) | 108 | 106 | 108 |
| [0.001, 0.01) | 578 | 447 | 562 |
| [0.01, 0.1) | 2358 | 384 | 1335 |
| [0.1, 0.5) | 3289 | 9 | 1245 |
| [0.5, 1) | 1991 | 0 | 745 |
| [1, 2) | 2259 | 0 | 868 |
| [2, 5) | 2876 | 0 | 1195 |
| [5, 40) | 2300 | 0 | 643 |

By the coordinate of the stored September witness (per-prism form at eta = 1e-5):

| stored witness coordinate | cases | flagged by the map |
|---|---|---|
| d_W | 9486 | 132 |
| ay2 | 1860 | 170 |
| ay3 | 1537 | 247 |
| ng1 | 1483 | 301 |
| ay1 | 464 | 13 |
| archived | 454 | 212 |
| ax1 | 268 | 0 |
| gap | 264 | 11 |
| ng2 | 172 | 68 |
| ax2 | 170 | 0 |
| ax3 | 38 | 0 |
| ng3 | 10 | 4 |
| bm_px | 4 | 0 |
| bm_py | 3 | 0 |

Exact strata among the 18,402 failures: zero wedge 0, zero speed 0, equal speed magnitude 3048 (stored: 3048).

### 8.5 Surrogate recovered population (over-forbid count)

SURROGATE: all indices 0..995899 not among the 18,402 failures; campaign membership unknown (the archive listing the 651,172 recovered IDs is not on disk). Flags here are counts, not bugs.

977498 machines; TIR reachable (m_TIR <= 0): 62547. Exact strata: zero wedge 0, zero speed 0, equal speed magnitude 2209.

| eta | form | TIR | INV | PHASE | SPEED | SIGN | PAIR | THIN | any ambiguity family |
|---|---|---|---|---|---|---|---|---|---|
| 1e-05 | pp | 62547 | 0 | 3770 | 0 | 0 | 0 | 635 | 3833 |
| 1e-05 | cls | 62547 | 0 | 2261 | 0 | 0 | 0 | 0 | 2261 |
| 1e-07 | pp | 62547 | 0 | 15 | 0 | 0 | 0 | 2 | 15 |
| 1e-07 | cls | 62547 | 0 | 11 | 0 | 0 | 0 | 0 | 11 |

| a_min (deg) | machines | flagged pp at 1e-5 | flagged class form at 1e-5 |
|---|---|---|---|
| [0, 0.001) | 71 | 68 | 68 |
| [0.001, 0.01) | 868 | 760 | 649 |
| [0.01, 0.1) | 12316 | 2935 | 1536 |
| [0.1, 0.5) | 60098 | 70 | 8 |
| [0.5, 1) | 73759 | 0 | 0 |
| [1, 2) | 137443 | 0 | 0 |
| [2, 5) | 321659 | 0 | 0 |
| [5, 40) | 371284 | 0 | 0 |

### 8.6 Interval verification of the constructed witnesses

Every flagged admissible failure (at eta = 1e-5 and at 1e-7, per-prism form) and a random sample of flagged surrogate machines had its witness pair (a, b) rebuilt from the closed form and checked with `certify_pair` on all 1600 samples at T = 80 s, tolerance 1e-3 in every coordinate: 2978 pairs (978 from the failure side), 2978 evaluated, 0 refused by a physical margin, 2978 confirmed impossible (common observation within eta of both, separation above 2 tau), 0 ambiguous but with separation not above 2 tau, 0 not ambiguous at that eta. Pairs with the analytic bound below the certified separation: 0. Quantiles of analytic bound / certified separation: 0: 1.75, 0.1: 3.66, 0.5: 8.92, 0.9: 49.5, 1: 3.45e+03.

| family | pairs checked | confirmed impossible |
|---|---|---|
| THIN | 393 | 393 |
| PHASE | 2585 | 2585 |

### 8.7 Inputs and hashes

- `experiments\results\lisa_2026_09_10\classification_all\cases.jsonl`: a64f0f61281d4e0fe95d2d40c63d895a2dfd83c28eebd30b7e14f71790c4bcfe
- `risley_lattice\model.py`: 4422748bd8b979c75503191f1fe44ec336b457a24bd48ecb50bcc6af78b34d8e
- `reverse_problem_v2\core.py`: 7e25bc358413cabc991b970624fc9125f63b8266b0b922e104d69930dfa2c4a6
- `risley_lattice\fmodel.py`: 82b00a83a83aaf7e6570d46dd0e711506d956755c3ae9a34e0e4a6f093adeeed
- `risley_lattice\ivx.py`: 1660e66726502a2cca811da006f06ba767d95ed228a7d48cfc538a2a1acd8f8b
- `risley_lattice\ambiguity.py`: 5da72efb51c522336e93dc4488ff2688f62143e86d931ae2fb434e9400bbb00e
- `experiments\analytic_impossibility_map.py`: 9b8504f9b958c6d5cafef4b1d0fd1a717d0dd822cc97956304c7b6d2f041ab8b

Python 3.11.4, numpy 1.26.4, elapsed 365 s, 12 worker processes, BLAS threads pinned to 1.

## 9. Summary

Captured fraction. At eta = 1e-5, tau = 1e-3, T = 80 s the map (per-prism
form) flags 946 of the 15759 witnessed admissible failures
(6.0 percent): 904 by PHASE, 312 by THIN,
1 by SPEED, none by INV, SIGN or PAIR. Among the 6701 cases whose
stored September witness proves impossibility at this eta it flags
925 (13.8 percent); it also flags 21 of the 9,058 cases that were
unresolved at this eta, which are new impossibility results (interval
verified). The class form flags 667. At eta = 1e-7 the map flags
32 (10 of the 200 stored-impossible, 22 new). Coverage is
confined to flat wedges: a_min below 0.001 degrees 106 of 108,
0.001 to 0.01 degrees 447 of 578, 0.01 to 0.1 degrees 384 of 2358,
0.1 to 0.5 degrees 9 of 3289, nothing above half a degree. The map's own
threshold is typically far above the stored witness threshold: median ratio
eta_map / eta* = 143, and the map is sharper than the stored witness in
2.1 percent of the cases. This is the cost of uniform constants (the
tabulated W_i^phi are 10^3 to 10^6 per radian where actual machines have 10 to
10^2); the user accepted it.

TIR. All 2643 interval-proved physical violations have m_TIR < 0, so the closed-form
chain captures every one of them. A further 258 admissible failures have m_TIR < 0
and lie outside the class although their 1,600 samples are physical.

Soundness. Zero violations in every check: the uniform gain table against
the exact Jacobian on 2000 random class machines at T = 10 s and 200 at T = 80 s
(minimum safety ratio 1.01), the witness record bounds against the actual
record difference on 10979 constructed pairs (minimum ratio 2.13), and the interval
certificate on 2978 rebuilt witness pairs (978 from the failure side, the rest a
random sample of flagged surrogate machines): 2978 confirmed impossible, none refused,
none with the analytic bound below the certified separation.

Over-forbid count. On the surrogate recovered population (977498 regenerated
truths, indices 0..995899 not among the failures, campaign membership unknown)
the ambiguity families flag 3833 machines at eta = 1e-5 (0.39 percent; PHASE 3770,
THIN 635; class form 2261) and 15 at 1e-7; 62547 (6.4 percent) have
m_TIR <= 0. By the user's criterion these are counts, not errors: the campaign
was noiseless and a flagged machine is genuinely ambiguous at that eta (all
sampled flags confirmed by the certificate).

What the map does not cover. (i) The dominant stored witness direction of the
September classification, the working distance (d_W, 9486 cases, of which the map
flags 132 through other families), together with gap and beam-position witnesses:
a rescaling trade between d_W and the wedge amplitudes with a second-order
remainder is not among the six requested families. (ii) Near-collision speed
pairs: PAIR is empty at these eta (g_PAIR of order 1e-13 to 1e-10 Hz with
uniform constants) and the paraxial co-rotating and counter-rotating families
at exactly equal speeds are only near-ambiguities, not bounded here; the
3048 exact-collision failures are not flagged. (iii) THIN at positions 2 and 3,
where the index of a flat plate is visible through the upstream-modulated
plate displacement unless the upstream wedges are below about half a degree;
a trade that also rescales the upstream wedges would be needed. (iv) INV,
SPEED and SIGN, whose uniform thresholds (1e-10 to 1e-6 degrees, 1e-13 to
1e-10 Hz) lie far below anything in the campaign box. (v) Machines near the
TIR edge, where every constant diverges. (vi) Search failures of the solver
and the solvable side, which remain per-instance (`certify_det2`). The
recovered population is a labelled surrogate until the campaign archive is
available again.
