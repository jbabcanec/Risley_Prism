> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_SHARED_CUT_2026_09_27.md)

# Shared glass and wedge cuts from paired-axis deflection energy

Date: 2026-09-27. Scope: exact necessary constraints for the retained canonical
axiswise optical graph, with all eighteen physical coordinates unknown. This is
an algebraic contraction primitive, not a reconstruction or convergence theorem.
No optical record, physical state, or forward-model value was evaluated.

## A two-axis envelope

Fix one physical prism and a sample. Write `a=tan(alpha)`, `n>1`,
`R^2=1+a^2`, and `kappa=n^2-1`. Its rotating coordinates satisfy
`U^2+W^2=a^2`. In the x-axis block take `V=U`, `Q^2=1+W^2`;
in the y-axis block exchange U and W. For each block the existing graph has

```
B^2+x^2=n^2,        t^2+u^2=1,
D=Q B-V x,         E=Q t-V u,
C=B-t,             Q(u-x)=V C,
D^2-E^2=R^2*kappa,  Q(D-E)=R^2*C.
```

Use the transmitted branch `Q,B,t,D>0`, `E>=0`. Cauchy applied to the
two rotations gives `D<=nR` and `E<=R`. Thus

```
C/Q = (D-E)/R^2 = kappa/(D+E) >= (n-1)/R.
(D-E)^2 <= D^2-E^2 = R^2*kappa,
```

where the second inequality has the nonnegative defect `2E(D-E)`.
Consequently `(n-1)/R <= C/Q <= sqrt(kappa)/R`. Multiplying each
axis gain by its rotating coordinate, squaring, and adding proves the new
paired-axis envelope

```
(n-1)^2*S <= e_k <= (n^2-1)*S,
S = a^2/(1+a^2),
e_k = (u_x-x_x)^2+(u_y-x_y)^2.
```

The proof retains signed and zero wedges, coincident speeds, every rotation
phase, and the closed critical-transmission boundary `E=0`. It uses no wedge
angle expansion. A single-axis version cannot provide this positive lower
bound: its rotating coordinate may vanish at a nonzero wedge.

## Shared hardware cuts across samples

Suppose a sound whole-cell direction enclosure proves `l_k<=e_k<=u_k`.
Set `L=max_k l_k` and `U=min_k u_k`. These aggregate endpoints do **not**
assert that the sample energies are equal or that their intervals overlap.
`L>U` is permitted and can carry useful material information.

The following three inequalities are necessary, using the existing graph
coordinates `a2=a^2` and `kappa=n^2-1`:

```
U*(1+a2)-a2*(kappa-2*n+2) >= 0,
a2*kappa-L*(1+a2) >= 0,
U*(n+1)-L*(n-1) >= 0.
```

They have degree at most two, and the last is linear in the shared glass
index. Its proof avoids dividing by either the wedge or its square. With
`gamma=(n-1)^2*S` and `Gamma=(n^2-1)*S`,

```
U*(n+1)-L*(n-1)
 = (n+1)*(U-gamma)+(n-1)*(Gamma-L) >= 0.
```

When `L>U`, this implies `n<=(L+U)/(L-U)`. When `U=0`, the first cut and
`n>1` force zero wedge while retaining the glass, speed, and phase fibers.
The algorithm itself does not divide by `L-U` and does not discard these
degenerate cases.

## Implementation and proof binding

`risley_lattice/optical_shared_cut_2026_09_27.py` exports:

- `hardware_energy_constraints(...)`: an exact algebra kernel. Its caller
  must independently establish the energy interval hypotheses above.
- `shared_optical_energy_cuts(graph,bounds,prism_index=0,sample_indices=None)`:
  checks the original eighteen-coordinate map, the actual source polynomial
  identities and branch bounds, encloses paired direction differences, then
  emits the three local constraints. Two samples require 41 source identities
  per prism. Missing or altered identities give an unresolved result.
- `constraints_for_cell(graph,bounds,certificate)`: rebuilds the proof from
  its source cell and current source graph and compares the exported cuts.
  It returns reconstructed constraints only for that cell or its subsets.

All scalar endpoints are exact integers or Fractions. Squaring a direction
interval is outward and includes zero precisely when the interval does.
The source fingerprint binds all source equations, inequalities, priors,
bounds, names, and sample metadata. Every original graph coordinate remains;
there is no hardware substitution or physical-existence claim. Narrowed
direction bounds are a caller obligation. Cuts from a child cell must be
discarded or regenerated when a later hull leaves that source cell.

The strict positive D requirement is checked from the supplied lower bound;
an unavailable positive enclosure returns unresolved. E may have lower bound
zero, so the implementation does not strengthen the native transmitted
closure to strict transmission. The source graph itself, including its
precise optical model and all uninspected equations, remains an obligation.

## Executed evidence and relaxation obstruction

`experiments/optical_shared_cut_2026_09_27_control.py` passes 35 exact checks.
Its report is
`experiments/results/constructive_turbo_2026_09_27/optical_shared_cut_2026_09_27.json`.
It checks free polynomial identities, actual symbolic graph source binding
for all three physical prism positions, source-cell scoping, corrupted
certificates and equations, retained zero-wedge branches, and an abstract
twenty-coordinate hardware/energy network retaining all eighteen shared
physical coordinates. The optical graph is constructed symbolically but is
never evaluated at a physical state or contracted.

In the abstract control, energy intervals are `[0,1/100]` and `[7/100,1/5]`,
so `L=7/100`, `U=1/100`, and the material cut gives `n<=4/3`.
The ordinary McCormick LP containing the two quadratic energy cuts admits
an exact rational lifted point with `n=97/55`. A numerical LP proposes the
point, but every row, equality, and bound is then checked independently in
exact rational arithmetic. The material cut is violated there by `-71/2750`.
Thus optimizing that existing relaxation alone cannot obtain the new bound;
this is an explicit relaxation obstruction, not an optimizer failure.
Adding the material cut allows the independently verified LP contractor to
certify the upper bound `4/3` to its conservative proof precision. All other
seventeen physical ranges are retained in this control.

The supplied native prior cell currently yields weak or trivial energy
endpoints. Observed-output constraints must first propagate through geometry
and transfer equations to tighten direction cells. This new cut preserves
the shared glass/wedge information once such enclosures exist; it does not
establish that they will become sufficiently tight, that any supplied cell
contains a physical solution, or that the full native inverse problem is
globally solved.
