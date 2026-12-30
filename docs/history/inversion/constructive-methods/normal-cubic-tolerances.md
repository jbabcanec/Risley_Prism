> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/NORMAL_CUBIC_TOLERANCES_2026_09_22.md)

# A finite coefficient-error allowance for the explicit normal cubic inverse

September 22, 2026. This note gives a finite perturbation theorem for the
explicit cubic preseed. It is stronger than a point Jacobian calculation
but narrower than a full18 native-record certificate.

## 1. Certified allowance and exact scope

Use the exact normal-incidence hardware witness

```
A=(1/10,1/8,-1/12), n=(7/5,3/2,8/5), d=100, g=6.
```

Source position is not an input or a known quantity. At normal incidence
the odd coefficients used below are source independent. Speeds, rotor
phases and incidence are not recovered or certified by this result.

Let the selected coefficient inputs differ from their exact witness
values by at most

```
|delta l_i| <= 16 eta,
|delta c_abc| <= 8 eta,
eta = 1/10^10.
```

The cubic inputs are `c003,c012,c021,c102,c300`; the linear inputs are
`l1,l2,l3`. These are coefficients of monomials in the independent rotor
coordinates, not derivatives with factorial factors.

**Finite conclusion.** Every coefficient vector in this entire box has
exactly one last-index root in `[1.599,1.601]`. On that root branch, the
explicit readout in `CUBIC_CONSTRUCTIVE_INVERSE_2026_09_22.md` is defined
and all eight recovered hardware coordinates differ from the witness
by strictly less than `.001` in their native units. Certified upper
bounds, rounded outward for display, are

```
wedge ax1:  0.0000006081 degrees,
wedge ax2:  0.000927389  degrees,
wedge ax3:  0.00000234148 degrees,
glass n1:   0.000000134246,
glass n2:   0.000061243,
glass n3:   0.000000850355,
distance d: 0.000095174,
gap g:      0.000075104.
```

The second wedge is the limiting coordinate. This is a finite bound
uniform over all permitted coefficient perturbations, including tuples
that are not the exact jet of another physical system. It certifies the
specified algebraic branch, not all roots outside its stated interval.

At the quartic DFT readout witness, native position noise bounded by eta
contributes at most `16 eta` to a linear coefficient and `8 eta` to a
cubic coefficient. Applying the present theorem to a real record also
requires the omitted optical tail, uncertain rotor coordinates and all
numerical discrepancies to fit within the total coefficient allowance.
Those additional terms have NOT been bounded by this control. Thus
`eta=1e-10` is not being asserted as a full18 optical noise threshold.

## 2. Uniform existence and uniqueness of the last-index root

Use the coefficient ratios and quintic from the cubic inverse note:

```
S=c003/l3^3,
u=(c012/(l2*l3^2))/S,
v=(c021/(l2^2*l3))/S,
c=n-1, K=n^2-n+1, D=uK+2c,
P(n)=v n(3n+1)^2 K-3(n+1)D^2+2c(3n+1)D.
```

Outward interval arithmetic over the complete coefficient box gives

```
P(1.599) in [0.004172503811602685, 0.004187953588562759],
P(1.601) in [-0.004173403844887923, -0.004157865752155522],
P_n([1.599,1.601]) in [-5.606431498501973,-2.739466824005025].
```

The endpoint signs and strict negative derivative hold simultaneously
for every input tuple. The intermediate value theorem therefore gives
one and only one root in this interval for each tuple. Interval Newton
retains all these roots. The subsequent mean-value refinement encloses
them inside approximately

```
[1.5999991496457122, 1.600000850354288].
```

The exact binary outward endpoints are recorded in the control output;
printed decimals in this note summarize the returned enclosures.

## 3. Why the error bounds are finite rather than linearized

Let `C` denote the eight coefficient inputs. The uniform root proof
defines a smooth root function `n3(C)` on the entire convex coefficient
box. Its partial derivatives satisfy the exact implicit identity

```
partial n3/partial C_j = -P_Cj/P_n.
```

Interval automatic differentiation encloses these derivatives over the
full coefficient box and the enclosing last-index interval. Those
derivative intervals are then propagated through the exact distance,
glass and wedge formulas. If `H_i(C)` is any recovered hardware
coordinate and `C0` the exact central coefficient vector, the
mean-value integral along the segment from `C0` to `C` proves

```
|H_i(C)-H_i(C0)|
    <= sum_j [sup_box |partial H_i/partial C_j|] cap_j eta.
```

The suprema are interval bounds over the whole box; the calculation
does not substitute the Jacobian at its center. Uniform root existence
on the box is established first, so refining the root interval using
this derivative inequality is not circular. Each refinement retains
every root before the derivative bounds are recomputed.

The control separately verifies in exact rational arithmetic that the
central quintic vanishes at `n3=8/5` and that the positive physical-root
readout at `C0` equals all eight declared hardware values. Thus the
mean-value estimate is an error bound relative to that exact witness.

For tighter finite propagation, the middle-index denominator is grouped
using `r2=L2/d` and `r1=L1/d`:

```
r1=(3n3+1)/(2+K W/((n3-1)S)),
n2=3/[d(r1+1-2r2)+3/n3],
W=c102/(l1*l3^2).
```

This is the same exact inverse; it avoids separately subtracting three
uncertain large distances. All required denominators and positive
radicals are checked over the bounding domains. The displayed native
radii also keep the recovered hardware strictly inside its original
parameter prior.

The arcsine conversion does not rely on an unvalidated inverse-trig
library call. Since `pi>3`, the native angle derivative is bounded by
`60/sqrt(1-A^2)` degrees per unit wedge sine. Outward interval square
roots and the whole-box amplitude bound give the stated angle radii.

## 4. What fails at larger allowances

The same complete calculation gives worst native-coordinate upper
bounds of about `.00998352` at `eta=1e-9` and `.213934` at `eta=1e-8`.
These bounds remain finite but do not establish the `.001` target.
At `eta=1e-7`, even the initial uniform endpoint-sign test is
inconclusive. None of those outcomes proves impossibility or describes
an actual noisy optical recovery.

The restrictive allowance is consistent with the explicit preseed's
sensitivity. Its eight chosen coefficients have a particularly weak
second-wedge direction. The later all-coefficient local fit can be much
better conditioned, as documented by the separate tangent audit, but
that improvement has not been substituted into this finite theorem.

## 5. Reproducibility and arithmetic contract

Run `python experiments/normal_cubic_tolerances_control.py`. The exact
rational witness coefficients, all interval endpoint/derivative checks,
implicit derivative bounds, root enclosures and native error bounds are
saved in
`experiments/results/normal_cubic_tolerances_2026_09_22/control.json`.

The proof uses the repository's `ivx` A-fp contract: outward binary64
interval arithmetic for rational operations and square roots. No
trigonometric or BLAS calls occur in the interval certificate. Rational
input conversion errors are included, and returned binary endpoints
are converted back to exact binary rationals before reuse. The code's
reported radii concern the exact mathematical readout of every allowed
input; error in a separately executed floating-point root solver must
be added before certifying its returned numerical value.

No optical records, archive cases or numerical optical recovery runs
were used. The remaining full18 task is to combine a finite physical
remainder/rotor allowance with an inverse and correction-neighborhood
certificate, including the other ten unknown coordinates.
