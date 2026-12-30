> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/PASS_SCREEN_PILOT.md)

# Pass-screen pilot: a region certificate over a class box, 2026-10-23

Question. Can one deterministic certificate cover EVERY truth in a class box
of the independent-axis model, with sane constants, instead of one truth at
a time? The pilot builds the region version of the second-order certificate
(`risley_lattice/certify_det2.py`) on the same interval machinery
(`fmodel.py`, `ivx.py`, `ivx2.py`), proves what it proves, runs it on one
class box, and reports the largest data error at which it closes.

Scope. Independent-axis model (`reverse_problem_v2/core.py` through
`risley_lattice.model.vec2pat`), 200 samples at 20 Hz, the 18-coordinate
prior of `model.py`. Not the coupled full-vector model of `research/full18`.
Nothing here is Lean-checked. No solver was run from the truth; the readout
measurement runs the blind first stage only.

Verdict in one line. No. The region certificate does not close at the 0.5
percent box at any data error; it does not even evaluate there. It closes
only on cells about 1e-2 to 1e-5 of that box per coordinate. Where it
closes, the data error is within a factor two of the point certificate's
eta* (1.2e-4 against 2.4e-4), so the collapse is in the cell size, not in
eta. Covering the 0.5 percent box with closing cells needs at least 1e8
cells by a rigorous one-coordinate bound and about 1e23 cells by the joint
measurement. The blind initializer does not deliver the Newton ball in any
coordinate, by factors of 1e2 to 1e6.

Files. `experiments/pass_screen_pilot.py` (deterministic, BLAS threads
pinned, 14 worker processes for independent evaluations only);
`experiments/results/pass_screen_pilot_2026_10_23/pass_screen_pilot.json`
(all constants, boxes, eta tables, readout summary, hashes, environment),
`readout_per_truth.json`, `pilot.log`. Wall time 3.0 hours, 2.5 of them the
4 percent torus sweep.

## 1. Class symbols and the pilot box

Class C: pairwise signed speed separation g = 0.1 Hz (both |N_i - N_j| and
|N_i + N_j|), |N_i| >= nu = 0.15 Hz, |ax_i| >= a_min = 2 degrees, and a
positive certified TIR margin at every rotation phase (which covers every
speed in the box, since the forward model depends on the speeds only through
the phases 2 pi N_i t + ay_i).

Center. Deterministic rule in `choose_center`: among seed-2026 battery cases
whose second-order point certificate closed with eta* >= 1e-4 and whose
class margins hold with the 0.5 percent box included, take the largest pair
separation. That is case 1: speeds (-2.2475, 0.9794, -0.2291) Hz, wedges
(-4.66, -5.22, 10.46) degrees, phases (14.59, -11.62, 5.50), glass (1.449,
1.783, 1.760), d_W 145.38, gap 11.79, beam angles (0.76, 16.29) degrees,
beam position (-0.516, -1.612). Point certificate recomputed at this
center: eta*_2 = 2.378e-4, contraction 0.81 at its closing box.

Boxes B0 at half-width f times the prior range in every coordinate, kept
inside the prior (only ng2 at 4 percent had to be shrunk, 0.0166 instead of
0.02):

| f | pair sep min | min abs(N_i) | min abs(ax_i) | certified TIR min over all phases | in class |
|---|---|---|---|---|---|
| 0.5 % | 0.680 | 0.194 | 4.48 | 0.0026 (13992 cells, none unresolved) | yes |
| 1 % | 0.610 | 0.159 | 4.30 | 0.0070 (16904 cells, none unresolved) | yes |
| 2 % | 0.470 | 0.089 | 3.94 | inconclusive: 113024 of 241632 leaves unresolved at 1.9 degree cells, no proven violation | no (nu fails) |
| 4 % | 0.190 | crosses 0 | 3.22 | inconclusive: 2.7e6 of 3.4e6 leaves unresolved | no (nu fails) |

The TIR check is a certified sweep of the phase torus in 15 degree cells
(`forward_iv` at t = 0 with the phases as the ay coordinates, all other box
coordinates at their half-widths), refined three times where inconclusive.
The 1 percent minimum is larger than the 0.5 percent one only because its
inconclusive coarse cell was refined; both are valid lower bounds. The
record-wise TIR margin at the center is 0.589; the torus minimum is small
because beam angle y is 16.3 degrees and ng2 = 1.78.

## 2. The region certificate as actually proved

Notation as in `certify_det2`. Scaled coordinates delta = (theta - x_c)/RG
around the cell center x_c. The class cell is B = {|delta| <= rho}
(componentwise). The Newton ball has scaled radii r > 0. The region is
R = {|delta| <= rho + r}. C = pinv(J_s(x_c)) is the center's preconditioner
for the scaled Jacobian, l1C_j = sum_i |C_ji| (rounded up), E0 the certified
bound on |C J_s(x_c) - I|, G = C H_mid the exact midpoint product, and
H_rad a certified bound on |H(zeta) - H_mid| for every zeta in R from the
second-order interval run `forward_iv2(x_c, (rho + r) RG)`. Put

    K = |E0| + |G|[rho + r] + |C| H_rad[rho + r]          (this is _box_K at radius rho + r).

Hypotheses. (H1) The rigor model of `ivx.py`: A-fp, A-libm, A-blas. (H2)
The branch margins (tir, fwd, graze and every sqrt argument) certified over
R by that run. (H3) Data y = F(theta*) + e with |e_i| <= eta for all 400
pattern coordinates and no sample mask. (H4) The inequality

    K r + eta l1C <= r   componentwise,                                   (*)

checked with the outward rounding covers of `certify_det2` (`certified_eta`
in the script).

Theorem. Under (H1) to (H4), for every theta* in B and every e as in (H3):

(a) The simplified Newton map T(x) = x - C (F(x) - y) maps the ball
{|x - theta*| <= r} into itself and contracts in the r-weighted max norm
with factor beta_r(K) = max_j sum_k K_jk r_k / r_j < 1. From every start in
the ball the iteration converges to the unique fixed point x^ in the ball,
and |x^ - theta*| <= b with b = (I - K)^-1 eta l1C <= r, computed by the
downward iteration d <- eta l1C + K d from d = r (every iterate valid).

(b) Every x in R with |C (F(x) - y)| <= eps satisfies
|x - theta*| <= (I - K)^-1 (eps + eta l1C). This bounds any fit that lands
in the region, the pipeline's TRF output included, from its checked
preconditioned residual; for the least-squares minimizer eps_j can be
taken as sqrt(400) eta times the 2-norm of row j of C.

(c) F is injective on R. Two machines in R whose patterns agree within
2 eta componentwise differ by at most 2 (I - K)^-1 eta l1C.

Proof. For zeta in R the mean value theorem on each gradient component
gives J_s(zeta) = J_s(x_c) + H_mid[delta_zeta] + rho with
|rho| <= H_rad[|delta_zeta|] <= H_rad[rho + r], so |C J_s(zeta) - I| <= K.
R is a box, hence convex, so for x, x' in R the segment average J-bar of
J_s satisfies |C J-bar - I| <= K as well, and C (F(x) - F(x')) =
(I + E-bar)(delta_x - delta_x') with |E-bar| <= K. With x' = theta*:
|T(x) - theta*| <= |T(x) - T(theta*)| + |C e| <= K |x - theta*| + eta l1C
<= K r + eta l1C <= r, which is the self-map; the contraction factor is the
weighted row sum, and (*) gives K r < r so beta_r < 1; Banach's theorem
gives (a), and |x^ - theta*| <= K |x^ - theta*| + eta l1C iterates to b.
(b) is the same identity rearranged: |x - theta*| <= |C (F(x) - y)| +
eta l1C + K |x - theta*|, and (I - K) is invertible with a nonnegative
inverse because the spectral radius of K is below one (K r < r with r > 0).
(c) with e = 0: |Delta| <= K |Delta| forces Delta = 0.

What the theorem does not say. It does not say the pipeline's TRF iterates
stay in the ball (TRF uses a variable Jacobian, bounds and a trust region;
(b) covers only where its output can be, given that it lands in R). It does
not say the blind initializer lands in the ball; that is the obligation
measured in section 4. It says nothing about truths outside the cell.

Largest closing eta for a fixed (rho, r): eta_max = min_j ((I - K) r)_j /
l1C_j. For a fixed evaluated region the best ball r <= r_max is a linear
program (`lp_ball`, HiGHS, O(1) scaling, tolerances 1e-10); its solution
is re-verified in certified arithmetic and used only when verified. In the
tables, "eta_best" is the larger of the cell-shaped ball r = s rho and the
LP ball, over s in {0.25, 0.5, 1, 2, 4}; the region is rho (1 + s).

## 3. Region results

### 3.1 The task's boxes and the uniform family

Uniform half-width f of the prior range in all 18 coordinates.

| f | interval model evaluates | closes | eta_best | min beta (cell ball) |
|---|---|---|---|---|
| 1e-8 | yes | yes | 2.2e-9 | 0.033 |
| 1e-7 | yes | yes | 2.2e-8 | 0.34 |
| 1e-6 | yes | yes (LP ball) | 2.2e-7 | 3.7 |
| 3e-6 | yes | yes (LP ball) | 5.3e-7 | 14 |
| 1e-5 | yes | yes (LP ball) | 3.5e-7 | 78 |
| 3e-5 | yes | no | | 523 |
| 1e-4 | yes | no | | 6278 |
| 3e-4 | partly | no | | 1.4e5 |
| 1e-3 | no (fwd, tir) | no | | |
| 0.5 % | no (sqrt argument Sn) | no | | |
| 1 %, 2 %, 4 % | no (sqrt arguments q, norm) | no | | |

At 0.5 percent the speed half-width is 0.035 Hz, so the rotation phase at
t = 10 s carries an interval of +-2.2 rad; cos and sin of it are enclosed by
[-1, 1] and every later square root fails. No eta exists for the requested
boxes. The largest uniform box that closes at all is 1e-5 of the range, at
eta 3.5e-7, 680 times below eta*. The best uniform eta is 5.3e-7 at 3e-6.

### 3.2 Sensitivity-shaped cells

The point certificate's closing box is proportional to l1C (the
noise-amplification vector), so rho = sigma l1C / max(l1C) is the natural
cell shape. Entries are eta_best (LP ball) and, in brackets, the
contraction of the cell-shaped ball.

| sigma | speed half-width | s = 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| 1e-4 | 5.0e-8 Hz | 1.4e-6 [0.005] | 2.8e-6 [0.006] | 5.6e-6 [0.008] | 1.1e-5 [0.012] | 2.2e-5 [0.021] |
| 3e-4 | 1.5e-7 Hz | 4.2e-6 [0.015] | 8.3e-6 [0.019] | 1.6e-5 [0.026] | 3.2e-5 [0.042] | 6.2e-5 [0.082] |
| 1e-3 | 5.0e-7 Hz | 1.3e-5 [0.064] | 2.6e-5 [0.082] | 5.0e-5 [0.12] | 8.9e-5 [0.22] | 1.2e-4 [0.50] |
| 2e-3 | 9.9e-7 Hz | 2.4e-5 [0.17] | 4.4e-5 [0.22] | 7.6e-5 [0.35] | 8.5e-5 [0.68] | none [1.7] |
| 3e-3 | 1.5e-6 Hz | 3.0e-5 [0.31] | 5.1e-5 [0.42] | 6.4e-5 [0.68] | none [1.4] | none [3.7] |
| 5e-3 | 2.5e-6 Hz | 2.4e-5 [0.73] | 1.5e-5 [1.0] | none [1.7] | none | none |
| 1e-2 | 5.0e-6 Hz | none [2.6] | none | none | none | none |
| 3e-2 | 1.5e-5 Hz | none [27] | none | none | none | margin |

Best cell: sigma = 1e-3, s = 4, eta_best = 1.203e-4, LP-ball contraction
0.46. Ratio to the point eta* at the same center: 0.51. The cell in native
units: speeds +-5.0e-7, 2.8e-7, 1.6e-7 Hz; wedges +-0.0039, 0.0024, 0.0017
degrees; phases +-0.0010, 0.00056, 0.00032 degrees; glass +-3.8e-4, 3.8e-4,
2.2e-4; d_W +-0.020; gap +-0.013; beam angles +-4.5e-4, 3.9e-4 degrees;
beam position +-0.0016, 0.0034. Relative to the 0.5 percent box that is
1.4e-5 (speeds), 0.02 (wedges), 0.006 (phases), 0.15 (glass), 0.03 (d_W),
0.2 (gap), 0.002 (beam angles), 0.03 to 0.07 (beam position).

Radius as a function of eta at that cell (cell-shaped balls r = s rho, each
with its own region):

| eta | closing s | error bound b at the smallest closing s (speeds, wedges, d_W) |
|---|---|---|
| 1e-7 | 0.25 to 4 | 9e-10 Hz, 7e-6 deg, 4e-5 |
| 1e-6 | 0.25 to 4 | 9e-9 Hz, 7e-5 deg, 4e-4 |
| 1e-5 | 0.25 to 4 | 9e-8 Hz, 7e-4 deg, 4e-3 |
| 3e-5 | 1 to 4 | 3e-7 Hz, 2e-3 deg, 1e-2 |
| 1e-4 | 4 only | 1e-6 Hz, 1e-2 deg, 6e-2 |
| 3e-4, 1e-3 | none | |

The Newton ball of the best cell (the LP ball at eta 1.2e-4), used as r0 in
section 4: speeds +-1.5e-6, 8.2e-7, 4.8e-7 Hz; wedges +-0.015, 0.009, 0.006
degrees; phases +-0.003, 0.0017, 0.0009 degrees; glass +-1.4e-3, 1.4e-3,
8e-4; d_W +-0.077; gap +-0.051; beam angles +-0.0012, 0.0015 degrees; beam
position +-0.004, 0.014. The fixed-point error bound b equals r there,
because eta is at its maximum for that ball.

### 3.3 How many cells would cover the box

One-coordinate widening. Starting from a tiny sensitivity cell (sigma =
1e-4, contraction below 0.01), each coordinate alone was widened until the
certificate stopped closing (s in {0.25, 1, 4}, LP ball). By monotonicity
of K in the region, no closing cell can be wider than this in that
coordinate while the others are at least this tiny cell, so the product of
the per-axis counts is a lower bound on the number of closing cells that
tile the box, measured at the center.

| coordinate | largest closing half-width | cells per axis, 0.5 % box (eta > 0) | cells per axis (eta >= eta*/100) |
|---|---|---|---|
| N1, N2, N3 | 2.5e-4, 2.8e-4, 3.2e-4 Hz | 142, 127, 108 | 354, 254, 216 |
| ax1, ax2, ax3 | 0.078, 0.12, 0.17 deg | 3, 2, 2 | 5, 4, 6 |
| ay1, ay2, ay3 | 0.50, 0.56, 0.63 deg | 1, 1, 1 | 1, 1, 1 |
| ng1, ng2, ng3 | 3.8e-3, 7.5e-3, 1.1e-2 | 1, 1, 1 | 2, 1, 1 |
| d_W, gap | 6.0, 0.52 (the 4 % cap) | 1, 1 | 1, 1 |
| bm_ax, bm_ay | 0.45, 0.079 deg | 1, 4 | 3, 7 |
| bm_px, bm_py | 0.40, 0.40 (the 4 % cap) | 1, 1 | 1, 1 |

Lower bounds on the cell count: 10^8.0 (any positive eta) and 10^11.0 (eta
within two orders of eta*) for the 0.5 percent box; 10^10.4 and 10^15.0 at
1 percent; 10^13.9 and 10^18.7 at 2 percent; 10^17.4 and 10^22.6 at 4
percent. The speed axes dominate: the frozen-preconditioner map stays
contractive only while the phase drift over the record, 2 pi dN T, is below
about 0.02 rad, and even that needs every other coordinate pinned.

Joint cell. All coordinates at their alone-maximal widths, shrunk by a
common factor lambda: lambda = 1, 1/2, 1/4, 1/8 fail (contraction 692, 136,
31, 7.8); lambda = 1/16 is the first to close, at eta 9.3e-6 (contraction
2.1 for the cell ball, closed by the LP ball); the best joint eta is 2.4e-5
at lambda = 1/64. A tiling of the 0.5 percent box by the lambda = 1/16
cell needs 2263 x 2031 x 1727 speed cells times 37 x 25 x 17 wedge cells
times smaller factors, about 10^22.6 cells; 10^28.0, 10^33.3, 10^38.6 at
1, 2, 4 percent. One region evaluation costs 1 to 4 seconds. These counts
are measured at the center of the box; cells elsewhere were not evaluated,
so they are estimates of the tiling cost, not a proof that a cleverer
tiling cannot do better.

Gershgorin on the interval J^T J, the other route named in the task, is
not viable even at the point: the scaled Gram matrix has condition number
1.1e5 (sigma_min^2 = 0.51) and the Gershgorin lower bound on its smallest
eigenvalue is -2.3e7.

## 4. Readout measurement (measured, not proved)

200 truths drawn uniformly from the 0.5 percent box (seed 20261023). For
each truth and each eta in {1e-6, 1e-5, 1e-4, 1.2e-4}, 21 sign patterns
of hard-bounded noise e = eta sign(v): the 18 rows of the pseudoinverse
of the scaled Jacobian (worst case for each coordinate of the linearized
least-squares estimate), the weakest right singular direction pushed
through the pseudoinverse, and two random patterns; plus the noiseless
pattern. The blind first stage is `extract_speeds` followed by
`angle_init` with `nominal_rest` (the pipeline's x0, before TRF). Errors
are compared with the Newton ball r0 of section 3.2.

| coordinate | median error, noiseless | median error, eta 1.2e-4 | max error, eta 1.2e-4 | median error / r0 |
|---|---|---|---|---|
| N1, N2, N3 | 1.1e-4, 1.1e-4, 5e-5 Hz | 1.6e-4, 2.0e-4, 9e-5 Hz | 4.5, 2.0, 0.69 Hz | 1e2 to 2e2 |
| ax1, ax2, ax3 | 0.07, 3.6, 5.9 deg | 0.08, 3.6, 6.0 deg | 22, 23, 28 deg | 5, 400, 900 |
| ay1, ay2, ay3 | 0.19, 0.24, 0.11 deg | 0.29, 0.36, 0.18 deg | 33, 30, 24 deg | 1e2 to 2e2 |
| ng1, ng2, ng3 | 0.10, 0.23, 0.21 | same | same | 70 to 260 |
| d_W, gap | 20.4, 3.3 | same | 21.1, 3.35 | 260, 64 |
| bm_ax, bm_ay | 0.29, 1.7 deg | same | 0.62, 2.45 deg | 240, 1160 |
| bm_px, bm_py | 0.52, 1.6 | same | 0.57, 1.66 | 120, 120 |

Noiseless, 19 of 200 truths get a wrong lattice (a speed off by more than
0.01 Hz) from the first stage; at eta 1.2e-4 it is 449 of 4200 runs, with 7
extraction failures. No truth lands inside r0 at any noise level, not even
in the nine spectral coordinates: the largest ratio to r0 is 2e6 noiseless
and 3e6 at eta 1.2e-4. Restricted to the 161 truths whose every pattern
keeps the lattice at eta 1.2e-4, the maximum wedge error is still 4.6, 7.7,
7.0 degrees and the maximum phase error 9.0 degrees. The nine non-spectral
coordinates are not read out at all: the first stage sets glass 1.55, d_W
125, gap 8.5, beam position 0 and the beam angles from the pattern mean, so
their errors are the distance of the box from those defaults; the wedge
readout inherits them through its gain calibration (3.6 and 5.9 degrees
for a 0.5 percent box, ax1 excepted). What the initializer must deliver for
the region theorem to apply is the ball r0 above; what it delivers is 1e2
to 1e6 times wider. The pipeline's 26 of 30 battery successes come from the
TRF basin, which the Newton-Kantorovich argument does not describe.

## 5. Verdict

Does the region certificate close at eta within two orders of magnitude of
the point certificate's eta* on the same case?

At the requested box (0.5 percent of range in all 18 coordinates): no. It
does not evaluate, so there is no eta. The same holds at 1, 2 and 4
percent, where in addition the box leaves the class in the speed margin.

At the largest cell where it closes (sigma = 1e-3 sensitivity shape, speed
half-width 5e-7 Hz): yes, 1.2e-4 against 2.4e-4. That cell is 1e-5 to 0.2
of the requested box per coordinate, and 10^8 to 10^23 such cells would be
needed to tile the box.

So the region technique fails the way September's did, but the collapse is
not eta going to 1e-20; it is the certified contraction region shrinking to
a phase-coherence scale of a few 1e-7 to 1e-4 Hz in the speeds while the
class box is 0.035 Hz wide, with a joint cell 1/16 of even the
one-coordinate limits. A frozen preconditioner cannot follow the Jacobian
across a box in which the record-end phase 2 pi N T moves by radians; a
preconditioner that follows the truth is the subdivision that was counted.
Separately, the blind first stage does not localize nine coordinates and
localizes the other nine 1e2 to 1e6 times too coarsely for any Newton ball
this certificate can grant. A pass screen for the blind pipeline on this
class needs a different argument for the polish stage than local contraction
around the truth, and a different readout for the geometry coordinates.

## 6. Reproduction

    python experiments/pass_screen_pilot.py

Python 3.11.4, numpy 1.26.4, scipy 1.10.1, Windows 11, 14 workers. SHA-256
of the script 7449d042...065a, of certify_det2.py 32a69323...ce88, of
fmodel.py 82b00a83...deed (full list in the JSON). The 4 percent torus
sweep dominates the run time; lowering TORUS_MAX_DEPTH to 2 cuts it to
minutes at the cost of more unresolved cells.
