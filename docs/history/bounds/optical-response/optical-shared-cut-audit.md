> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_SHARED_CUT_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the shared deflection-energy cuts

Date: 2026-09-27. Reviewer: inverse_graph agent.

**Verdict: pass within the declared whole-cell source-graph contract.** I found
no correctness defect in `risley_lattice/optical_shared_cut_2026_09_27.py`.
The material inequality follows from the paired-axis optics and retains zero
wedges, continuous unknown glass, and the closed critical exit branch. It does
not assume the deflection energies are equal at different times.

The independently written control is
`experiments/optical_shared_cut_independent_audit_2026_09_27.py`; its source-bound
report is
`experiments/results/constructive_turbo_2026_09_27/optical_shared_cut_independent_audit.json`.
It passes **185 checks**, including corruption of all 123 source identities
checked across all three physical prism indices on a symbolic two-sample graph.
No optical observations, physical states, forward evaluations, or contractions
of actual optical equations were executed.

## Independent mathematical derivation

For one prism and sample, let `A=a^2`, `R=sqrt(1+A)`, and `kappa=n^2-1`.
The shared rotor identity is `U^2+W^2=A`. On either axis, the chosen primary
component `V` and secondary component satisfy `Q^2=1+secondary^2`, hence
`Q^2+V^2=R^2`. The two axes use opposite primary/secondary assignments; this
swap is essential to the sum of squares below.

Write the incoming transverse component as `x`, its glass root as `B`, and
the outgoing components as `u,t`. With

```
D = QB - Vx,             E = Qt - Vu,
S = Qx + VB = Qu + Vt,
```

the independently expanded orthogonal identities are

```
D^2 + S^2 = R^2 n^2,
E^2 + S^2 = R^2,
D^2 - E^2 = R^2 kappa.
```

The actual checked roots and unit identity supply the first two equalities;
the tangential equation supplies the common `S`. The graph also explicitly
retains the shared invariant. On the checked cell, `n>1`, `D>0`, and `E>=0`.
Thus `D>E`, `D<=Rn`, and `E<=R`. Consequently

```
D-E = R^2(n^2-1)/(D+E) >= R(n-1),
(D-E)^2 <= D^2-E^2 = R^2 kappa.
```

The first denominator is positive; this proof does not divide by a wedge or
by the critical normal component `E`. For the upper inequality, the difference
between the right side and `(D-E)^2` is exactly `2E(D-E)>=0`.

The source equations `Q(u-x)=VC` and `Q(D-E)=R^2 C`, with `Q>0`, give

```
u-x = V(D-E)/R^2.
```

Squaring its nonnegative coefficient bounds on each axis, then using
`V_x^2+V_y^2=U^2+W^2=A`, proves, for every sample `k`,

```
(n-1)^2 A/(1+A) <= e_k <= (n^2-1) A/(1+A),
e_k = (u_x-x_x)^2 + (u_y-x_y)^2.
```

The two axes can have different `D,E,C` values. Only their material and rotor
amplitude are shared; the derivation does not equate their optical states.

## Cross-sample elimination

Suppose each sample energy is independently enclosed by `[l_k,u_k]`. Define
`L=max_k l_k` and `U=min_k u_k`. There is no requirement that these intervals
overlap: different samples need not have equal energy.

The common material/amplitude envelopes imply the two implemented inequalities

```
C_upper = U(1+A) - A(kappa-2n+2) >= 0,
C_lower = A kappa - L(1+A) >= 0.
```

An independent exact polynomial expansion verifies

```
(n+1)C_upper + (n-1)C_lower
 = (1+A)[U(n+1)-L(n-1)] - 2A(kappa-n^2+1).
```

Both multipliers on the left are positive, the last term vanishes by the
checked material identity, and `1+A>0`. Therefore the additional material cut

```
U(n+1) - L(n-1) >= 0
```

is valid without dividing by amplitude or energy. If `L>U`, it gives the
conditional upper bound `n <= (L+U)/(L-U)`; this does not turn `L>U` itself into
an inconsistency. If `A=0`, all actual energies vanish. The lower cut correctly
rejects `L>0`, and `L=U=0` preserves the invisible zero-wedge branch. The proof
also holds with `E=0`, so it does not silently replace the closed transmitted
outer model with a stronger regularity condition.

## Source and certificate audit

The wrapper checks the actual physical coordinate names/order, material square
and invariant equations, paired-axis rotor norm, both face-normal root
identities, glass roots, output unit equations, tangential equations, and both
normal invariant equations. It verifies positive `Q,B,t,D`, nonnegative `E`
and `A`, and `n>1` on the supplied cell. Linear interval subtraction followed
by exact interval squaring gives sound paired-axis energy bounds. No derivative,
small-wedge, separated-speed, fixed-glass, or fixed-upstream premise is used.

The replay function binds the source graph fingerprint, full coordinate cell,
sample selection, both axis ports, energy enclosures/aggregates, checked source
identities, and exact exported constraints. It reconstructs the cuts from the
actual graph instead of trusting a reported material coefficient. Every target
coordinate must be contained in the source cell, including coordinates absent
from the three final hardware polynomials.

Independent controls cover all three prisms; required-source equation
corruptions; missing branch/material lower bounds; zero-wedge and critical
cells; malformed certificates; modified sample or axis bindings; changed
aggregates and cut polynomials; source graph mutation; and broadening of an
unrelated source coordinate. No defect was found.

The wrapper recognizes necessary source identities; it does not independently
reprove equivalence of the entire reduced graph to the original strict optical
model. The caller must supply independently valid whole-cell bounds and keep
all original constraints enforced. Wide default direction bounds can make the
cuts uninformative. The audit establishes soundness of these necessary cuts,
not full-prior contraction strength, physical existence, or reconstruction.
