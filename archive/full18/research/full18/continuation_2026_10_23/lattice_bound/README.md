# Lattice coefficient bound for the coupled model: step 1 of the layered inverse

October 23, 2026. Scope: the exact coupled full-vector Snell model (three
ordered two-face prisms, exact 3D refraction and surface intersections), all
eighteen native parameters unknown over the native prior, and the October 13
roundtrip record `continuation_2026_10_13/roundtrip_demo/scan_input.json`
(200 samples at times k/20, hard componentwise error eta = 1/2000000, SHA256
beginning fe1a194d, full value in the results file). The held-out truth was
not read. Nothing in this folder recovers parameters.

**Verdict: no. Layer 1 cannot exclude speeds on this record.** The number of
lattice coefficients that a sound bound of the proposed kind must retain
exceeds the 400 data rows by a wide margin at every level of the analysis:

| Level | Retained multi-indices (k and -k counted separately) | Status |
| --- | ---: | --- |
| Certified Cauchy bound, strongest declared class that contains the compatible witness, K(0.866, 0.6) | 40,775,300 (96,483,974 once the neglected tail must be below eta/2) | certified, outward interval arithmetic |
| Necessary limit for any bound of this framework on that class (explicit class member with a Snell branch point at strip distance 2.064) | at least 2,046 | certified |
| The record-compatible witness itself (torus FFT, aliasing error certified below 2.8e-28) | 1,100 nonzero indices plus the constant term; 1,071 needed for its own tail to fall below eta/2 | numerical FFT in double precision |
| Rows of data | 400 (200 per screen coordinate) | |

Each retained index pair (k, -k) is two real unknowns per screen coordinate,
so even the witness's own coefficient support gives 1,100 real unknowns
against 200 rows per coordinate. An LP with that many free coefficients and
box constraints of the Cauchy type is not infeasible for a wrong speed cell;
there is nothing for layer 1 to exclude. Step 2 was therefore not run.

## 1. Setting

Write G(theta_1, theta_2, theta_3) for the screen position as a function of
the three rotor angles, with every other parameter fixed; the initial phases
are absorbed into theta_j. G is 2 pi periodic in each angle. The record is
G(phi + 2 pi N t_k), so its time series is sum over k in Z^3 of
c_k exp(i k . phi) exp(2 pi i (k . N) t), where c_k are the Fourier
coefficients of G on the 3-torus. A speed cell test that fits "lattice
coefficients within a priori bounds" needs, for every multi-index k, a bound
B_k with |c_k| <= B_k valid for every system that could have produced the
record, and it must retain every k with B_k above the chosen threshold. The
task's threshold is eta/400 = 1.25e-9. A count means the number of nonzero
k in Z^3 with B_k > 1.25e-9, k and -k counted separately.

If G is analytic on the closed polystrip |Im theta_j| <= sigma_j and bounded
there by M, the contour shift theta_j -> theta_j - i sigma_j sign(k_j) gives
Cauchy's estimate |c_k| <= M exp(-sum_j sigma_j |k_j|). For an index whose
support is S (the set of j with k_j nonzero) only the angles in S are shifted,
so the estimate may use the sub-polystrip in which only those angles are
complex, with its own half-width sigma^(S) and its own sup M^(S). This is the
product structure the analysis uses: seven supports, seven pairs
(sigma^(S), M^(S)).

The circuit (the unit-ray form used by every certified evaluation in this
repository): q is the transverse direction cosine of the current ray and p
its position on the flat entry plane; for prism j with wedge slope w = tan|a_j|,
index n, and exit-plane slope u = w (cos theta_j, sin theta_j),

    H = sqrt(n^2 - |q|^2),  P = H - u.q,  delta = P^2 - (1 + w^2)(n^2 - 1),
    R = sqrt(delta),  c = (n^2 - 1)/(P + R),  Z = H - c,  q' = q + c u,
    A = 3 + u.p,  pe = p + q A/P,  B = ell - u.pe,  p' = pe + q' B/Z,

with ell the gap after prisms 1 and 2 and the screen distance d after prism
3. The quantities that can vanish in the complex domain are H (incoming glass
radicand), delta (exit radicand, zero at critical refraction), P and P + R
(internal ray parallel to the exit face), and Z (outgoing ray perpendicular to
the axis). The exit normal itself has no branch point: cos^2 + sin^2 = 1
holds identically for complex angles, so the axial component cos a_j of the
exit normal is constant.

## 2. Which margin: what the record proves and what the strip needs

**What the record proves (Part D, exact).** At each of the 200 sampled orbit
points every record-compatible system in the native prior has R3/Z3 > mu with
mu = 567353/1000000. This re-derives the October 13 argument for this record:
0 <= B3 <= 3 + d and d - u3.F = (R3/Z3) B3, so R3/Z3 <= mu would force
u3.F >= 50 - 53 mu, while u3.F <= tan(18 deg) |F| and |F| at a sample is at
most sqrt((|x| + eta)^2 + (|y| + eta)^2) <= 61.33900. The comparison is done
in exact rational arithmetic after an interval enclosure of tan(pi/10). The
record's largest coordinate magnitude is 61.306377.

**What the strip needs.** Cauchy's estimate needs G analytic on a complex
neighbourhood of the entire real 3-torus. The record constrains G at 200
points of one orbit on that torus and nowhere else. A margin proven at the
sampled orbit points says nothing about the rotor orientations the record
never visits, and the native prior contains systems with total internal
reflection at some orientations (the critical witnesses of report section 7A
lie inside the prior). The sample margin is moreover only for prism 3 and
only relative to Z3; upstream margins are not forced by the data even at the
samples (the report's upstream exposure construction places prism 2 exactly at
critical refraction while fitting a sample).

**This step cannot be made rigorous on the compatible class.** The extension
of any margin from the 200 sampled orbit points to the whole torus is not a
theorem; it is a physical assumption. Following the task's allowance for
declared physical assumptions, the analysis declares a transmission class
and then shows that the verdict does not depend on which class is declared.

**Declared class K(zeta, eps).** A system of the native prior belongs to
K(zeta, eps) when, at every point of the real 3-torus (every rotor
orientation, not only the sampled ones), for every prism j: the exit
radicand delta_j >= eps, and the axial direction cosine of the outgoing ray
Z_j >= zeta; the incident beam's axial cosine is also at least zeta. Then
automatically H_j >= sqrt(n^2 - 1 + zeta^2) >= 0.83, P_j >= sqrt(eps + 0.69),
and |q| <= sqrt(1 - zeta^2) on every ray segment. Physically: the scanner
transmits at every orientation with clearance eps from critical refraction,
and every ray stays inside a cone of half-angle arccos(zeta) about the axis.

**Which classes are admissible for this record.** The October 13 roundtrip
estimate (`roundtrip_demo/solver_result.json`, recovered_theta) is a
record-compatible system: the saved 80-digit audit certifies all 400
residuals below eta, and this script re-checks the residual at 4.85e-7. It is
used here only as an existence witness, never as an initial point. A
certified interval sweep of its circuit over a 48^3 torus grid (Part B) gives
its torus minima delta_j >= (0.799, 0.762, 0.693), Z_j >= (0.931, 0.914,
0.880), |q_j| <= (0.366, 0.406, 0.475), and its torus supremum |G| <= 61.564.
So the witness lies in K(0.880, 0.692) and in no class with zeta > 0.880 or
eps > 0.692. Any class that excludes a compatible system is unsound for this
record; the rows of the table with zeta = 0.95 or 0.99 are shown only to
display the trend.

## 3. The tube calculus (certified strip widths and sups)

The strip width and the polystrip sup are computed by a sound propagation of
complex perturbations through the circuit, with every real quantity ranging
over its class interval. A scalar tube is a pair (X, r): the complex value is
x + delta with x real in the interval X and |delta| <= r. A 2-vector tube is
(N, r): real part of Euclidean norm at most N, perturbation of Euclidean norm
at most r. The rules, each an elementary inequality:

- sum: (X1 + X2, r1 + r2); product: (X1 X2, |X1| r2 + |X2| r1 + r1 r2) with
  |X| the largest magnitude in X; dot product of vectors: range
  [-N1 N2, N1 N2] and radius N1 r2 + N2 r1 + r1 r2 (Cauchy-Schwarz for the
  complex bilinear form).
- reciprocal of a tube with X.lo > r: range 1/X and radius
  r/(X.lo (X.lo - r)), since |1/(x+delta) - 1/x| = |delta|/(|x||x+delta|).
- square root of a tube with X.lo > r: range sqrt(X) and radius
  r/(sqrt(X.lo) + sqrt(X.lo - r)), since |sqrt z - sqrt x| =
  |z - x|/|sqrt z + sqrt x| and Re sqrt z >= sqrt(Re z) >= sqrt(x - |delta|);
  Re z > 0 keeps the principal root analytic and equal to the physical root on
  the real torus.
- the complexified exit-plane slope: for theta -> theta + i y with |y| <= s,
  |cos(theta+iy) - cos theta|^2 + |sin(theta+iy) - sin theta|^2 =
  (cosh y - 1)^2 + sinh^2 y, so u = w (cos, sin) has real norm exactly w and
  perturbation at most w kappa(s), kappa(s) = sqrt((cosh s - 1)^2 + sinh^2 s).
- class margins enter as intersections of real ranges (delta >= eps,
  zeta <= Z <= 1, |q'| <= sqrt(1 - zeta^2), P >= sqrt(eps + (1+w^2)(n^2-1)));
  the perturbation radius is unchanged by an intersection.

Every singular quantity (H, delta, P, P + R, Z) must satisfy X.lo > r; if it
does, G is analytic on the polystrip and |G| <= N_G + r_G there. All radii
grow monotonically with the strip widths, so for each support S the largest
common half-width sigma^(S) of its angles with a singularity-free circuit is
found by bisection on a 1e-4 grid, and M^(S) is the sup at that width. The
arithmetic is mpmath.iv at 30 decimal digits (outward rounded); the lattice
counts are exact integer sums of compositions; the tails are closed geometric
sums in interval arithmetic. The real ranges are the full class intervals
with no subdivision in the eight optical parameters, so the certified widths
are conservative for the prior classes; section 4 quantifies this with a
necessary limit.

## 4. Results over the prior classes

Threshold eta/400. "count" is the certified number of nonzero indices
retained; "tail" is the certified sum of the bounds of the neglected
indices; the next column is the count needed for that tail to fall below
eta/2 (it is far above the count at eta/400 in every class, because
thousands of neglected bounds sit just below 1.25e-9). "y*" is the necessary
limit of section 4.1 and "optimistic" the count that limit allows.

| class K(zeta, eps) | sup real torus | sigma single (1, 2, 3) | sigma pairs (12, 13, 23) | sigma joint | M joint | count | tail | count for tail <= eta/2 | y* | optimistic count |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| K(0.5, 0.05) | 625 | 0.0006, 0.0037, 0.0420 | 0.0005, 0.0006, 0.0034 | 0.0005 | 1,481 | 2.3e14 | 3.3e4 | 1.7e15 | 0.460 | 204,262 |
| K(0.5, 0.3) | 607 | 0.0205, 0.0484, 0.2114 | 0.0143, 0.0188, 0.0398 | 0.0135 | 32,326 | 1.6e10 | 2.1 | 5.9e10 | 1.230 | 11,520 |
| K(0.7, 0.3) | 331 | 0.0331, 0.0755, 0.2916 | 0.0230, 0.0301, 0.0606 | 0.0215 | 20,256 | 3.8e9 | 0.50 | 1.3e10 | 1.230 | 11,520 |
| K(0.866, 0.3) | 180 | 0.0596, 0.1276, 0.4366 | 0.0408, 0.0531, 0.0997 | 0.0376 | 8,991 | 6.5e8 | 0.088 | 2.0e9 | 1.749 | 4,088 |
| K(0.866, 0.6) | 177 | 0.1807, 0.2969, 0.7608 | 0.1141, 0.1518, 0.2212 | 0.1014 | 81,870 | 4.1e7 | 5.3e-3 | 9.6e7 | 2.064 | 2,046 |
| K(0.95, 0.6), excludes the witness | 101 | 0.2861, 0.4295, 1.0975 | 0.1750, 0.2362, 0.3185 | 0.1539 | 101,012 | 1.2e7 | 1.4e-3 | 2.6e7 | 2.521 | 1,158 |
| K(0.95, 0.9), excludes the witness | 101 | 0.4814, 0.6421, 1.3837 | 0.2891, 0.3850, 0.4704 | 0.2489 | 176,946 | 2.9e6 | 4.0e-4 | 5.6e6 | 3.638 | 376 |
| K(0.99, 0.9), excludes the witness | 49 | 0.6640, 0.8400, 2.0761 | 0.3959, 0.5321, 0.6246 | 0.3403 | 367,737 | 1.2e6 | 1.7e-4 | 2.2e6 | 4.012 | 376 |
| K(0.99, 1.2), excludes the witness | 48 | 0.8792, 1.0473, 2.3175 | 0.5325, 0.6953, 0.7775 | 0.4526 | 103,495 | 4.5e5 | 6.5e-5 | 7.8e5 | none found | |

Per-support sups and counts are in `lattice_bound_results.json`. The strip
for prism 3 is always the widest because its perturbation passes through no
downstream prism; the joint width is smallest because all three
perturbations compound through the last two divisions by Z. The sups M^(S)
are dominated by the perturbation radius of G at the strip boundary, not by
the real-torus sup; this is the usual trade between M and sigma in a Cauchy
estimate and only enters the count through ln M.

### 4.1 A necessary limit: the framework cannot do much better

The certified widths above are conservative, so the certified counts could in
principle be reduced by a sharper real-range analysis. A limit on any such
sharpening comes from an explicit class member. Take the incident beam at
transverse direction cosine |q| with axial cosine at least zeta, prism 1 with
wedge slope w and index n, and prisms 2 and 3 flat (zero wedge is in the
prior; a flat prism has delta = 1 - |q|^2 and leaves Z unchanged). For prism 1
exactly, P(theta) = H - w|q| cos(theta - alpha) and delta = P^2 - P_c^2 with
P_c^2 = (1 + w^2)(n^2 - 1). The torus minima are closed forms, attained at
cos(theta - alpha) = 1, so membership in K(zeta, eps) is checked exactly. For
such a member delta vanishes at the complex angle alpha + i y* with
cosh y* = (H - P_c)/(w|q|): a branch point of the Snell square root at
distance y* from the real torus. Every strip "in which Snell's square roots
stay away from their branch points" is therefore narrower than y* in theta_1
for this member, and the same construction placed at prism 2 or 3 limits the
other two widths. A grid search over (n, w, |q|) inside each class, followed
by an interval verification of the chosen member and of y*, gives the y*
column. The "optimistic count" is the number of nonzero k with
61.306 exp(-y* |k|_1) > eta/400: it uses the largest conceivable width for
every support and the smallest conceivable sup (every compatible G reaches
61.306 at sample 0), two limits that cannot hold simultaneously, so it is a
strict lower bound on what any bound of this framework retains.

For the strongest admissible class K(0.866, 0.6) the member has n = 1.35,
wedge 17.72 degrees, |q| = 0.287 (beam 16.7 degrees), torus minima
delta = 0.600 and Z = 0.908, and y* = 2.064. The optimistic count is 2,046,
already above the 400 rows. The two rows with an optimistic count of 376
belong to classes with zeta = 0.95 or 0.99, which exclude the compatible
witness and are unsound for this record; even there the certified count is
above a million.

## 5. Product structure and coupling

Two parts of the product structure are used and one is shown to give
nothing over the prior.

- Per-support strips and sups (section 1) are used throughout; they widen
  the strips for single-index coefficients by a factor of 2 to 8 over the
  joint width.
- Per-support counting: single-index indices contribute at most a few
  thousand in every class; the counts are dominated by the three-index
  octahedron, whose number of points grows as the cube of ln(M/thr)/sigma.
- Coupling suppression. The coefficient with support {a, b} is the Fourier
  coefficient of the interaction term G_ab (the part of G that is neither a
  function of theta_a alone nor of theta_b alone), and G_ab is a mixed
  difference: G_ab is bounded by |u_b - u_b'| |r_a - r_a'| times the mixed
  second derivative of the downstream map with respect to the exit slope of
  prism b and the ray state after prism a. The first two factors carry the
  wedge slopes w_b and w_a, which is the suppression the task anticipates.
  But the second derivative must be bounded on a neighbourhood that contains
  real points at distance up to 2 w_b from the polystrip point in u_b (the
  mixed difference compares with an arbitrary real orientation of prism b),
  and a Cauchy estimate for it divides by the radii of a further enlargement.
  Over the native prior w_b reaches tan(18 deg) = 0.325, and a perturbation of
  2 w_b = 0.65 in u already exceeds the margin of P = H - u.q for |q| above
  0.5; the tube calculus returns no finite constant for the enlarged
  neighbourhood on any class of the table. The prefactor is a product of
  small numbers only when the wedge slopes are small, and the prior does not
  bound them; the data do not either (d is unknown in [50, 200], the beam
  angles in [-25, 25] degrees).

The compatible witness shows what the suppression is for a system with
wedges of 5.74 degrees (numerical FFT, Part C). Largest |c_k| by total order
and support size:

| total order |k|_1 | single index | two indices | three indices |
| ---: | ---: | ---: | ---: |
| 1 | 3.75 | | |
| 2 | 0.098 | 0.143 | |
| 3 | 0.0035 | 0.0218 | 0.0160 |
| 4 | 1.4e-4 | 1.7e-3 | 2.2e-3 |
| 5 | 6.1e-6 | 2.1e-4 | 3.1e-4 |
| 6 | 2.8e-7 | 2.1e-5 | 3.9e-5 |

At equal total order the mixed coefficients are larger than the single-index
harmonics, not smaller: the single-index coefficients decay at a fitted rate
of 3.1 to 3.4 per unit index, the mixed ones more slowly in |k|_1. Of the
witness's 1,100 retained nonzero indices, 42 are single-index, 352 two-index
and 706 three-index.

## 6. The compatible witness: a lower bound that needs no declared class

Any sound uniform bound must retain every index at which some compatible
system has |c_k| > eta/400. The witness is compatible, so its own
coefficient support is a lower bound on the retained set, independent of
every assumption in sections 2 to 4.

- Part B (certified): tube calculus at the witness's exact binary64
  parameters with its certified torus margins gives strip half-widths
  2.154, 2.229, 2.054 (single), 1.613, 1.489, 1.550 (pairs), 1.250 (joint),
  sups below 480, and hence an aliasing error of a 128-point-per-angle FFT
  below 2.75e-28 for |k_j| <= 16 (sum over the aliases of the joint Cauchy
  bound). The certified Cauchy count for the witness alone is 12,214, eleven
  times its actual count: the gap between a Cauchy bound and the coefficients
  for one fixed system.
- Part C (numerical, double precision): the FFT on the 128^3 grid (the 64^3
  grid gives identical counts) has 1,100 nonzero indices with |c_k| > eta/400
  (791 at ten times the threshold, 1,475 at a tenth), maximum |k|_1 = 11,
  maximum |k_j| = 7 on each rotor. Its own neglected tail with these 1,100
  retained is 2.05e-7 (x) and 1.15e-7 (y); to bring the tail below eta/2 the
  retention must grow to 1,071 (x) and 981 (y) of the largest coefficients.
  The evaluation at the sample times reproduces the record to 4.85e-7, the
  saved audit's value.

## 7. Verdict

Count below 400 would mean layer 1 can exclude speeds. The counts are:
certified 4.1e7 on the strongest admissible declared class (9.6e7 with the
tail requirement), at least 2,046 for any bound of this framework on that
class, and 1,100 for the one compatible system in hand, whose coefficient
support alone already gives 1,100 real unknowns per screen coordinate against
200 rows. The exponential decay of the torus coefficients is real (the
witness's rate is about 3.2 per unit index) but the three-dimensional index
set is too large: with M of order 60 and eta/400 the retained octahedron has
radius ln(M/thr)/sigma = 24.6/sigma, and even at the witness's own rate that
is about 8 in |k|_1, with 1,100 points inside it.

Two further obstacles stand behind the count, recorded for completeness:
the torus margin that sets the strip is a declared physical assumption and
not a consequence of the record (section 2), and the neglected tail at
threshold eta/400 exceeds eta in every class of the table, so the threshold
itself would have to be lowered. This route fails for this record. Step 2
(the speed-cell LP branch-and-bound) was not run.

## 8. Files and reproduction

- `lattice_bound.py`: the whole computation (Parts A to E). From the
  repository root:

      python research/full18/continuation_2026_10_23/lattice_bound/lattice_bound.py

  About eight minutes, single core; most of it is the interval tail sums for
  the weak classes and the 48^3 torus sweep of the witness.
- `lattice_bound_results.json`: every number above with per-support detail,
  the traces of the tube ranges and radii per prism, the exact rationals of
  Part D, the explicit members of Part E, and the SHA256 of the record, the
  witness file and the script.
- Arithmetic contract: Parts A, B, D and E use mpmath.iv (outward rounded,
  30 digits; 60 for the tan(pi/10) enclosure) and exact Fractions; the
  lattice counts are exact integers. Part C is a numpy double-precision FFT
  and is labelled numerical wherever it is quoted; its aliasing error is
  certified by Part B, its roundoff is not certified, and the counts at ten
  times and a tenth of the threshold show that no plausible roundoff changes
  the conclusion.
- Not used: `truth.json`; the independent-axis model `risley_lattice/`;
  any hash-bound imported file (none was edited).
