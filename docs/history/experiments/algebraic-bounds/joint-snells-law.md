> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/global_joint_exclusion_2026_11_01/algebra/README.md)

# Joint-axis Snell bounds and exact normal-gap contraction

This folder contains an exact, prior-wide joint optical bound and two actual
full-record contractor executions. The model is the earlier independent-axis
model on the exact `k/20` clock. The coupled-vector full18 theory is separate.
All eighteen native physical parameters remain unknown. No candidate or
generating vector is used by the derivation or contractor runs.

## Proven joint bound

For one prism write the unit-face components as `s_x,s_y`, with
`s_x²+s_y²=sin²(ax)`, and let `x,y` be its two incoming horizontal air-direction
components. The corresponding tangential quantities are

```
q_x = x*sqrt(1-s_x²) + s_x*sqrt(n²-x²),
q_y = y*sqrt(1-s_y²) + s_y*sqrt(n²-y²).
```

Set `A=x²+y²`, `B=s_x²+s_y²`, and `Z=s_x²*x²+s_y²*y²`. After expanding the
squares, the absolute cross term has two Cauchy bounds:

```
sqrt((n²B-Z)(A-Z)),
sqrt(Z*(2n²-A-n²B+Z)).
```

Including the common term `A+n²B-2Z`, the first bound decreases in `Z` and the
second increases. They meet at `Z=AB/2`. Consequently

```
q_x²+q_y² <= A+n²B-AB + 2*sqrt(AB*(n²-A/2)*(1-B/2)).
```

This expression increases with `A,B,n` on the checked domain. It uses the same
glass index and the shared rotor-circle radius across both axes. Independent
axis bounds do not retain that correlation.

The first prism's entire original-prior rectangle is transmitted and forward.
Its exact Snell derivatives and odd reflection bound absolute outgoing
direction by the positive beam/face/glass endpoint. A covering of **4,096
closed orientation cells**, with exact outward rational square roots and
trigonometric caps, proves

```
u_1x² + u_1y² <= 418713/500000 = 0.837426.
```

This is a covering computation, not a sampled maximum. Substitution into the
joint tangential bound proves for the second prism's normalized exit roots
`chi=sqrt(1-q²)` that

```
chi_2x² + chi_2y² >= 76699/12500000 = 0.00613592.
```

For the reduced-transfer graph's scaled roots `E=R*chi`, `R²=1+a²`, the emitted
quadratic cut is

```
E_2x² + E_2y² >= (76699/12500000)*(1+a_2²).
```

Thus both second roots cannot be at most `1/20`; the exact contradiction gap
is `14199/12500000`. An individual root can still be zero under this necessary
cut. No individual transmission-margin assumption is inserted.

The constants use the **original native wedge/beam limits of 18° and 25°** and
stored-binary glass endpoints. They must not be asserted over the entire older
coarse angular outer box `|a|<=1/3, |beam tangent|<=1/2`. The actual runs add
outward enclosures of the original native priors and retain every original
optical equation and guard. The new cuts preserve all original-prior physical
points, without claiming equivalence to the broader coarse graph.

## Cancellation-preserving normal-gap variables

The second run uses the invertible substitution `D=E+w` throughout every
quadratic polynomial. It preserves the original `D` bounds as slabs on `E+w`.
The shared invariant becomes `w²+2Ew=rho`, and the gain identity becomes
`Qw=(1+a²)C`. All old rows are substituted and inversely replayed exactly.
No physical coordinate or variable count changes; the critical closure `E=0`
remains represented.

Scaling matters:

- Native unit-face variables: `D=cB-sx`, `chi=ct-su`, `w=D-chi`;
  `w²+2chi*w=n²-1`, `w>=n-1`, and `C=B-t=c*w`.
- Reduced-transfer variables: `D=QB-Vx`, `E=Qt-Vu`, `w=D-E`;
  `w²+2Ew=(1+a²)(n²-1)` and `w>=sqrt(1+a²)(n-1)`.
- Original homogeneous exporter: multiply that invariant by its incoming
  direction scale `H`; the right side is `(1+a²)H(n²-1)`.

`C>=n-1` is unsafe. An exact native-prior transmitted counterexample in
`scaling_contract.json` has `C=12/25 < n-1=1/2`.

## Actual frozen-record outcomes

Both runs use all 200 observations with SHA256
`da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5`, their exact
stored-binary eta, original priors, original branch constraints, prior/output
margins, 400 joint energy cuts, and 1,200 exact shared-glass identities after
eliminating the per-axis glass root from those identities.

| Representation | Seconds | Constraint visits | Bound updates | Physical interval changes |
|---|---:|---:|---:|---:|
| Original variables plus joint cuts | 49.016 | 64,110 | 17,729 | 0 |
| Normal-gap substitution plus joint cuts | 55.625 | 66,328 | 16,068 | 0 |

Both reach a fixed point and return unresolved. Update counts across different
variable representations are not measures of contraction strength. The first
count equals the earlier native-prior baseline's count. These tests do not
localize speeds, glass, wedges, geometry, or sources. They establish no global
0.001 recovery.

The positive control excludes the joint near-critical **internal-state** box;
it is not a newly localized native parameter box or a physical existence proof.

## Reproduction and evidence

`joint_axis_bounds.py` derives the bounds; `joint_bound_certificate.json`
contains every orientation-cell upper bound and source hashes. Exact replay,
three tampering controls, 100 Cauchy/root checks and 20 shared-glass algebra
checks pass. `joint_overlay.py` checks the source graph before emitting cuts.

Run from the repository root with BLAS threads pinned by the runner:

```
python experiments/global_joint_exclusion_2026_11_01/algebra/run_joint_contractor.py --samples 200
python experiments/global_joint_exclusion_2026_11_01/algebra/run_joint_contractor.py --samples 200 --normal-gap --steps 100000
```

Completed evidence files are not overwritten. The mathematical derivation and
controls are independent of statistical/Fisher estimates, local truth boxes,
and physicality between measured times. No paper or frozen solver files were
edited.
