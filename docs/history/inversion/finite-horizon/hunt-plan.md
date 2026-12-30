> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_HUNT_PLAN_2026_09_21.md)

# T5 hunt: where a perfect bound can come from

September 21, 2026. Working note, markdown only. The target and its
criterion are unchanged and T5 is open. This note records one measurement
that explains why every attempt so far stalls on the 10 second scan, and
the route it suggests. No archive input, no search over parameters.

September 22 correction and new route. The measurements below do not prove
an information floor or the absence of a decomposition at ten seconds.
They are diagnostics of particular upper bounds, with truth-only constants.
The last-prism full response now has a finite algebraic inverse: a
25-coefficient implicit relation, guaranteed readout from 33 distinct squared
tilts in its stated regime, and a strictly monotone scalar inverse. See
[the proof](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md). The companion
[targeted readout](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TARGETED_FINITE_SCAN_READOUT_2026_09_22.md) bounds only the
frozen-state values needed by that inverse and keeps their shared noise.
Neither result yet supplies all-competitor constants for the original scan.

## 1. The measurement

A scan is the torus function G evaluated along the rotor orbit
gamma(t) = ay + 2 pi N t. A record of length T visits only a curve on the
three-dimensional torus of rotor configurations. How much of the torus it
covers is a number: the covering radius, the largest distance from any
rotor configuration to the nearest configuration actually visited
(experiments/identifiability_layer2.py, mode coverage; one axis, where the
position depends on cos gamma only and the torus folds to a cube):

| record | case 0 radius | pointwise error | case 7 radius | pointwise error | case 3 radius | pointwise error |
|---|---|---|---|---|---|---|
| 10 s | 0.72 rad | 8.5e-3 | 0.70 rad | 6.1e-3 | 0.82 rad | 7.9e-1 |
| 30 s | 0.62 | 2.6e-3 | 0.48 | 3.1e-4 | 0.55 | 3.6e-2 |
| 100 s | 0.35 | 2.5e-5 | 0.29 | 5.9e-6 | 0.42 | 3.6e-3 |
| 300 s | 0.15 | 3.2e-8 | 0.17 | 9.2e-8 | 0.28 | 1.5e-4 |
| 1000 s | 0.054 | 8.1e-12 | 0.067 | 4.4e-11 | 0.14 | 5.8e-7 |
| 3000 s | 0.031 | 9.6e-14 | 0.041 | 9.1e-13 | 0.057 | 4.4e-10 |

"Pointwise error" is the error, as a fraction of the pattern scale, of
reconstructing G at an arbitrary rotor configuration from the visited ones
by local interpolation of the best order up to 8, estimated as
L_k rho^k / k! with L_k = sum |m|^k |zeta_m|. It is an estimate: it uses the
derivative norms of the true system and ignores the constant of the
interpolation scheme. Case 3 has an 18 degree wedge and much larger
derivative norms.

Reading, corrected September 22. At 10 s the largest nearest-neighbor
distance over the random test configurations is typically about 0.7 rad.
The calculation samples 6,000 test points, so this is not a certified
covering radius. The omitted interpolation constants and truth-only
derivative norms prevent either a certified reconstruction claim at a few
hundred seconds or an impossibility claim at ten seconds. These numbers
diagnose the tested interpolation bound, not every possible use of the data.

## 2. Why this matters for a perfect bound

Once G is known pointwise on the torus with an explicit error, the inverse
problem decomposes (theory note, section 2.6): the last prism is read at
frozen upstream states, then prisms 2 and 1 are explicit formulas. The
twelve coupled shape coordinates become one problem with four nonlinear
unknowns (A_3, n_3, and the two incidence angles, the rest entering
affinely) and two problems with two unknowns each that are monotone. That
is the decomposition the earlier global attempts were missing. The frozen
states need not be visited exactly: a certified linear functional can
estimate their values from the moving record. Whether its error is small
enough at ten seconds remains open.

So there are two different statements to hunt:

1. Long record (minutes). A perfect, explicit bound looks reachable in
   theory by: rotor confinement from the spectrum with explicit margins
   (Lemma D); pointwise reconstruction of G with an explicit error from
   the covering radius and class bounds on derivatives; layer stripping
   with explicit moduli. Each step is finite-dimensional and small.
2. The 10 s record. A useful decomposition has not yet been certified.
   The new targeted-functional route is an alternative to full torus
   reconstruction; its class bounds and conditioning must be proved.

## 3. Steps of the long-record hunt, in order

A. Rotor step with explicit finite-window constants: generator lines
   dominate (Lemma D margins); leakage bounded by the window and a class
   bound on the total amplitude of the other lines.
B. Pointwise reconstruction lemma: for a competitor within epsilon of the
   data on the record, |G'(gamma) - I`[data](gamma)`| <= Lambda epsilon + c L_k
   rho^k / k!, with Lambda the constant of the local interpolation on the
   actual visited configurations (computable from the rotor alone) and L_k
   a class bound on derivatives of the torus function (from Theorem T and
   its derivatives in a declared regime).
C. Last prism with an explicit modulus: from values of the response at a
   few tilts and a few frozen upstream states, recover (A_3, n_3, d_W) and
   the entering rays. Four nonlinear unknowns; closed-form equations. First
   attempt: analytic, through monotonicity in the tilt and the index.
D. Prisms 2 and 1: Lipschitz constants of the explicit formulas of section
   2.6 (F = 2 c_1^2 T / (2 c_2 - c_1^2 T), A = c_1 / F), with finite
   differences in place of derivatives.
E. Assemble into one explicit confinement radius as a function of the
   allowance, the record length and the class constants.

Open risk, stated now: step C may not yield to analysis, and steps A and B
need class constants that are only finite away from total internal
reflection, so the statement will be for a declared regime of competitors,
not for the whole prior box.

## 4. Second route: lifting and relaxation (linear algebra on monomials)

Asked by the user on September 21: can linear algebra do for the shape
what it did for the speeds. What linear algebra already gives: the speeds
and phases (matrix pencil, lattice fit), the low-order amplitudes (linear
least squares), and the four parameters that enter affinely (both offsets,
gap, workpiece distance). Everything else enters through Snell's law, which
is a linear projection followed by a normalization, that is a square root:

    sin c = sigma cos phi + kappa sin phi,   kappa = sqrt(n^2 - sigma^2),   cos c = sqrt(1 - sin^2 c),

with sigma = sin(theta_in). The tangential part is exactly linear in
(sigma, kappa); the index enters only through kappa^2 + sigma^2 = n^2, which
is linear in the squares. Implicitization (one polynomial relation between
position and the three tilts, whose coefficient vector would be a null
vector of a monomial matrix, the exact analogue of the matrix pencil) is
not feasible for three prisms: the chain has eight nested square roots, so
that polynomial has degree 256 in the position.

What is feasible is the lifted form. Give every square root its own
variable and a quadratic equation (w^2 = 1 - A^2 u^2, C^2 = 1 - q^2, kappa^2 =
n^2 - sigma^2), and every product that appears in the transfer a variable.
The model becomes a sparse system of quadratic equations: a few shared
unknowns and about nine auxiliaries per prism, per sample, per axis, with
each sample touching only its own auxiliaries. The moment (sum of squares)
relaxation of such a system is one semidefinite program, which is linear
algebra on the monomials of degree up to four. Minimizing and maximizing a
parameter over the relaxation gives an outer bound on that parameter over
the whole prior in one convex solve. It is not a search, the certificate
is an algebraic identity, and it can be made rigorous after the fact by
verifying the dual solution in interval arithmetic (the bounded variables
give the needed moment bounds). The sparsity (one clique per sample, and
within a sample one clique per prism linked through the ray between
prisms) keeps the blocks small.

The unknown is tightness: whether the order-2 relaxation is tight enough
for these optics, since order 3 is out of reach at full size. Test on the
smallest piece first: one prism, one axis, known tilt shape, unknowns
(A, sin theta_in, kappa, d_W, Q), order 2, one clique of fifteen variables
per sample. Result recorded below.
