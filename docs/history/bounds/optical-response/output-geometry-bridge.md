> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_GEOMETRY_BRIDGE_2026_09_27.md)

# A division-free bridge from optical outputs to shared geometry

Date: 2026-09-27. Source: `risley_lattice/output_geometry_bridge_2026_09_27.py`.
Control: `experiments/output_geometry_bridge_control_2026_09_27.py`.
Report: `experiments/results/universal_attack_2026_09_27/output_geometry_bridge_control.json`.

## What is added

The exact optical output equations now admit a checked quadratic extension
that cancels each axis's unknown source and beam term, combines samples from
both axes through the same unknown geometry, and supplies constraints solely
among the resulting coefficient minors. No upstream hardware is fixed. The
new relations hold even at a zero determinant; no rank condition or division
by a source gain is introduced.

This is a concrete extension of the **actual symbolic reduced optical graph**.
Every original equation and guard remains, along with all eighteen physical
coordinates. For three symbolic samples, four selected within-axis pairs and
two cross-axis pivots add 18 variables, 30 equalities, and 4 inequalities. All
added constraints have degree at most two in the extended variables. They can
therefore enter the existing polynomial contractor and verified quadratic LP
without converting unknown coefficients into fixed numerical coefficients.

Only graph construction and exact polynomial algebra were executed. No optical
observations were instantiated, no physical state or optical forward model was
evaluated, and no contractor was run on actual optical equations. Effectiveness
for the requested joint optical inverse remains unmeasured.

## Relation to prior work

`RAY_TRANSFER_ELIMINATION.md` already proves the exact transfer formula below.
`OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md` and
`ATTACK_GLOBAL_EXCLUSION_2026_09_17.md` already cancel source coordinates in
same-axis pairs and characterize the compatible two-dimensional geometry
fiber at fixed nonlinear coordinates, including the zero-gain boundary.
Those results are not new here.

The new component retains all transfer coefficients as **variables in one
shared graph**, adds their pair and cross-axis minors with verified defining
equations, propagates native geometry bounds through rank-free quadratic
cones, and verifies that every new equality is an exact polynomial consequence
of the actual source equations. These are redundant equations for the exact
model, but not generally redundant in its quadratic McCormick relaxation. An
exact strictness certificate for the output block is given below. Determinant
elimination and redundant lifting are standard algebraic techniques; no
general novelty claim is made for them.

## 1. Cancel source and beam without fixing either

For sample `r` on axis `a`, write the graph's actual equation as

```
Y_r = K_r (s_a + 6 b_a) + 3 H_r + g J_r + d T_r,
```

where `d=d_W`, `g=gap`, and `T_r` is the third prism's output slope. Both source
coordinates, both beam coordinates, all material/rotor parameters, and both
geometry coordinates remain unknown. The same `s_a,b_a` appear at every sample
of that axis; the same `d,g` appear on both axes.

For two samples on the **same** axis define

```
D_rs = K_s T_r - K_r T_s,
G_rs = K_s J_r - K_r J_s,
R_rs = K_s (Y_r - 3 H_r) - K_r (Y_s - 3 H_s).
```

Introducing each of `D,G,R` by its quadratic definition gives the exact
quadratic consequence

```
R_rs = d D_rs + g G_rs.                                      (1)
```

If `e_r` denotes the original output residual, the unlifted identity is

```
R_rs - d D_rs - g G_rs = K_s e_r - K_r e_s.
```

The factors `K_s K_r(s_a+6b_a)` cancel identically, before taking any interval
bounds. There is no division by `K_r` or `K_s` and no assumption that they are
strictly positive. The implementation requires two samples on the same axis;
mixing axes at this step would wrongly cancel two different source/beam terms.
Only the explicit initial-offset term cancels; the coefficients still depend
on the unknown beam directions through the retained optical equations.

## 2. Link axes through the same distance and gap

Choose any two pair rows, numbered 1 and 2. They may come from different axes.
Introduce three quadratic minors

```
Delta = D_1 G_2 - D_2 G_1,
Nd    = R_1 G_2 - R_2 G_1,
Ng    = D_1 R_2 - D_2 R_1.
```

Then

```
Nd = d Delta,                 Ng = g Delta.                  (2)
```

For any further pair row `j`,

```
Delta R_j - Nd D_j - Ng G_j = 0.                             (3)
```

Equations (2) preserve and constrain the original unknown geometry coordinates.
Equation (3) eliminates both geometry coordinates from a consistency relation
among the variable output/transfer minors. Its validity does not rely on
`Delta != 0`. At `Delta=0`, equations (2) give `Nd=Ng=0`, and (3) may become
uninformative. The original output equations and every pair relation remain
present, so no rank-deficient branch is discarded or falsely reconstructed.

For an independently justified whole-cell distance interval `[L,U]`, (2)
also gives the quadratic necessary cone

```
(Nd - L Delta) (U Delta - Nd) >= 0.                          (4)
```

The gap interval gives the same expression with `Ng`. This is sign independent:
on (2), its left side is `Delta^2 (d-L)(U-d)`, nonnegative for either determinant
sign and at zero. Zero-width geometry intervals are also allowed. No sign split
or reciprocal lower bound is needed.

Let `E=Nd-d Delta`. The exact polynomial identity used to check (4) is

```
(Nd-L Delta)(U Delta-Nd)
 = Delta^2(d-L)(U-d) + E[(U+L-2d)Delta-E].
```

The second term vanishes on the checked equality (2); the first is nonnegative
on the supplied cell. This proof remains valid through zero wedges, collisions,
critical outer branches, and negative signed propagation lengths whenever the
original output equations hold. It adds none of those restrictions.

## 3. Checkable identities and scope

Each auxiliary has a quadratic defining equation and an exact rational outer
interval obtained from the **whole supplied source cell**. For each derived
equality the implementation records polynomial multipliers of earlier exact
equations. Their sum is checked coefficient by coefficient, with no evaluation
at a candidate or finite grid. For example, the lifted version of (1) includes
its three defining-equation corrections in addition to `K_s e_r-K_r e_s`.
The distance/gap equations are checked against the minor definitions and pair
relations. Equation (3) is the exact combination

```
Delta*(R_j-d D_j-g G_j)
 - D_j*(Nd-d Delta) - G_j*(Ng-g Delta).
```

The adapter binds used output names and indices to their actual polynomial
equations, verifies the eighteen-coordinate interface, and copies the full
source graph. It does not supply a new equivalence proof for uninspected
upstream optical equations. The prior semantics remain those of the supplied
reduced graph, including stored-binary native glass bounds, rational angular
outer caps, the ideal rational time grid, and closed strict-guard relaxations.

`verify_output_geometry_bridge` reconstructs the extension from the source
graph, source cell, and selected pairs/pivots. It compares complete graph
fingerprints instead of trusting reported cuts, bounds, or displayed proof
objects. `bridge_for_cell` additionally checks every target coordinate lies
inside the certified source cell before attaching the extension. Broader cells,
source mutations, corrupt derived equations, reversed cone signs, and changed
auxiliary bounds are refused as unresolved. Inherited auxiliary bounds remain
valid on subsets.

Observation inequalities are not numerically instantiated here. In an eventual
run, their outward bounds on the existing `Y` variables can enter the source
cell, while all data constraints remain enforced. Any constraints already in
the source graph are copied; constraints supplied separately to a contractor
must also be supplied separately to the extended contractor. The generator
does not silently absorb external constraints it was never given.
In particular, `Y` remains the exact model-output variable. A noisy measured
value must not replace it in these exact equalities; its deterministic error
allowance enters through the retained observation inequalities and output box.

Selecting finitely many pairs/pivots controls size. Construction and rational
bit caps return unresolved without an extension, preserving the source problem.
They never certify emptiness. Auxiliary interval bounds may be wide on the full
prior, and no useful global runtime or contraction rate follows from this
bounded construction.

## 4. A strict strengthening of the output-block LP

The gain over merely restating the output equations can be proved without an
optical observation or physical state. Consider an algebraic specialization of
the output block with free symbols

```
Z = q S,       Z = K S,       K = 2q,
q in [1,2], K in [2,4], S in [0,1], Z in [1,2].
```

`Z` is a free positive output **symbol**, not an observed value. This
specialization is not claimed to be attainable by the optical model. It is a
test of the exact output block's relaxation, with the source/beam combination
represented by one shared `S` and other affine terms formally set to zero.

The base McCormick LP admits the rational pseudo-point
`q=3/2,K=3,S=1/2,Z=1`, with independent lifted product slots `qS=1,KS=1`.
The control checks every exact normalized LP equation, inequality, and bound.
Those product slots deliberately disagree with multiplication; this is not a
nonlinear or physical witness.

Pair cancellation adds `K Z - q Z=0`. Let its lifted products be `A=KZ` and
`B=qZ`. Two of their standard box McCormick inequalities are

```
A - K - 2Z + 2 >= 0,
q + 2Z - 2 - B >= 0.
```

Together with `q-1>=0`, they sum exactly to

```
(A-B) - (K-2q) - 1 >= 0.
```

The two checked equalities would make this `-1>=0`. Thus the augmented
quadratic LP is empty although the original output-block LP has an exact
pseudo-point. This is an exact short Farkas certificate; no numerical optimizer
or physical evaluation is involved. It proves strict relaxation strengthening
for this output algebra, not empirical optical contraction on the native prior.

## Validation and remaining obligation

The current source-bound control passes 41 checks, including twelve all-domain
derived-equality identities, four sign-free cone identities, full source and
all-eighteen-coordinate retention, opposite-pair determinant degeneracy,
singleton geometry, local scope, resource fallbacks, corruption rejection,
axis/beam equation binding, and the exact LP strictness certificate.

Independent review in `OUTPUT_GEOMETRY_BRIDGE_INDEPENDENT_AUDIT_2026_09_27.md`
passes 29 additional checks, including a second polynomial engine for the
ideal identities, independently reconstructed auxiliary intervals, whole-cell
scope, and source/constraint corruption. It found no correctness defect.

The bridge removes a specific implementation gap: observation variables can
now participate in coefficient-dependent, cross-sample and cross-axis shared
geometry cuts without freezing upstream hardware. It does not prove those cuts
are sharp enough to localize the optical system. A compatible physical output,
full-prior confinement, and full eighteen-parameter reconstruction remain open.
