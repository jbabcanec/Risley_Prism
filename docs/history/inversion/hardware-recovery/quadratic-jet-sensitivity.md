> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/QUADRATIC_JET_SENSITIVITY_2026_09_22.md)

# Exact bounded-error sensitivity of the physical quadratic jet

Date: 2026-09-22. This is a quantitative audit of the constructive
coefficient inverse, independent of optical recovery experiments.

**Finding.** Using all twenty coefficients instead of the particular
twelve-row rank witness improves the best bounded-error linear distance
readout by a factor about 19.07 at the rational witness. Even after this
improvement, its coefficient-box amplification is about 7.24 million.
The small-wedge contraction proof therefore does not by itself provide a
useful noise guarantee. The calculations below give exact finite
constants for the tangent observation model and a concrete better local
coefficient chart; they do not certify a nonlinear inverse radius.

## 1. Precisely which observation problem is bounded

Let `J` be the exact 20-by-12 rational Jacobian saved in
`experiments/results/quadratic_physical_2026_09_22/rank.json`. Its witness is

```
alpha=(1/10,1/8,-1/12), n=(7/5,3/2,8/5),
d=100, g=6, px=2, py=-3, sigma_x=sigma_y=0.
```

The parameter order is
`(alpha_1,alpha_2,alpha_3,n_1,n_2,n_3,d,g,px,py,sigma_x,sigma_y)`.
With `A=epsilon alpha`, the exact center quadratic map divided rowwise
by `epsilon^degree` has this same Jacobian for every positive epsilon.
This homogeneity is exact, not a truncated scaling argument.

The coefficient order in each axis is
`(constant,l1,l2,l3,q11,q22,q33,q12,q13,q23)`.
At the DFT rotor witness of the constructive note, bounded native sample
noise `|e_k|<=eta` projects inside the coefficient box with caps

```
b=(7,16,16,16,4,4,4,4,4,4),             for each axis.
```

After normalization the caps are `b_j(epsilon)=b_j/epsilon^degree(j)`.
This audit solves the **linear** observation problem

```
observed coefficient perturbation = J v + e,
|e_j| <= b_j(epsilon) eta.                               (1)
```

The box discards the correlations between projected errors. It also
omits uncertain rotors, omitted optical orders and numerical arithmetic.
An upper bound for (1) is usable in a larger error budget once those
terms are included. A lower bound for this enlarged coefficient box is
NOT a lower bound for the original native-sample experiment.

## 2. Exact primal and dual certificates

For coordinate `i`, any vector `w` satisfying `J^T w=e_i` gives the linear
readout `w^T observed`. Its worst error in (1) is at most

```
gamma_i <= sum_j b_j(epsilon) |w_j|.                     (2)
```

Conversely, if a parameter direction `v` satisfies
`|(Jv)_j|<=b_j(epsilon)`, the two linear-model parameters `+eta v` and
`-eta v` can both produce zero observations using allowed errors.
Every estimator therefore has coordinate error at least `eta |v_i|`
on one explanation. Consequently

```
|v_i| <= gamma_i <= sum_j b_j(epsilon) |w_j|.             (3)
```

Linear-programming duality identifies the exact minimax constant with
the minimum right side. No statistical assumptions are used.

`experiments/quadratic_jet_sensitivity_control.py` uses numerical LPs only
to propose sparse primal supports and dual directions. It reconstructs
each primal from `J^T w=e_i` with exact rational elimination. It
rationalizes each dual and scales it until all inequalities in (3) hold
exactly. Every reported bracket is checked with rational arithmetic.
Thus a numerical optimizer's status or tolerance is not part of the
certificate. Thirty-six brackets, for twelve parameters and three
epsilon values, have relative gaps below `6e-8`.

Full exact primal vectors, dual directions, bounds and comparisons are
saved in `experiments/results/quadratic_physical_2026_09_22/sensitivity.json`.

## 3. Finite constants and a better coefficient chart

At `epsilon=1`, the certified upper bounds, rounded here, are

```
glass n1:          36,611.266651
glass n2:          47,050.456290
glass n3:          60,312.011736
distance d:    7,243,666.813477
gap g:           480,670.466379
source px:        38,747.513546
source py:        57,589.624086
direction sigma_x:   312.463704
direction sigma_y:   464.309136
```

These are position-coefficient noise amplification constants. Directions
are sine coordinates, not degrees. The three alpha constants are about
2283.42, 3044.16 and 2340.06; native wedge amplitudes are `A=epsilon alpha`.
Converting to native angle coordinates requires the appropriate arcsine
derivatives and degree conversion.

The specific twelve-row chart used to prove full rank has distance bound
`138,114,215.939803`, versus `7,243,666.813477` using all twenty rows.
The ratio is about `19.0669`. Glass bounds improve by factors between
18.78 and 19.29. This is a concrete improvement in the chart, without
claiming that the physical problem became that much better conditioned.

Assemble the twelve certified primal rows at epsilon one into a matrix
`W`. Then `WJ=I` exactly. The twelve combined coefficients `W C` therefore
define a local physical chart whose Jacobian is exactly the identity at
the witness. This supplies an alternative to selecting twelve literal
rows. Its inverse still needs a nonlinear neighborhood bound, but the
point sensitivity and the bounded-error improvement are proved. Keep
the chosen chart fixed while applying the smooth defect-correction
argument; adaptive row selection is not automatically a smooth map.

For orientation only: a distance error bound below `.001` from this
linear coefficient-box calculation at epsilon one would require
`eta` below roughly `1.38e-10`. This number is NOT a certified physical
noise threshold: nonlinear error, the actual sample-error correlations
and every omitted error source must still be treated.

## 4. The small-wedge noise tradeoff has explicit constants

The exact optimized distance gains are approximately

```
epsilon=1:       7,243,666.813477,
epsilon=1/2:    14,896,328.551427,
epsilon=1/4:    31,430,501.721654.
```

The fixed epsilon-one left inverse is valid for every positive epsilon.
Grouping its absolute weights by coefficient degree gives the exact
upper-bound form `C0+C1/epsilon+C2/epsilon^2`. The saved rational constants
imply, for example, the following rounded-outward bound for distance:

```
gamma_d(epsilon)
    <= 622 + 7,038,237/epsilon + 204,809/epsilon^2.        (4)
```

There is also a certified quadratic-only lower direction. The script
constructs exact rational vectors in the kernel of all constant and
linear coefficient rows, while keeping the absolute quadratic images
at most four. Dividing such a vector by epsilon squared is feasible in
the dual problem for every epsilon. This proves

```
gamma_d(epsilon)  > 204,808/epsilon^2,
gamma_n1(epsilon) >     988/epsilon^2,
gamma_n2(epsilon) >     825/epsilon^2,
gamma_n3(epsilon) >    2565/epsilon^2.                   (5)
```

Again these are lower bounds for (1), not for the full nonlinear native
experiment. They make the tradeoff within this readout precise:
small wedges improve the noiseless `O(epsilon^2)` correction factor,
while the glass/distance tangent noise gain eventually grows at least
like `epsilon^-2`. The upper and lower leading coefficients are very
close: the saved distance lower coefficient is about `204808.281679`,
versus upper coefficient `204808.282388`. Both are exactly verified
rational bounds; their printed decimals are descriptive.

## 5. What this does and does not settle

The spectral DFT witness eliminates a severe matrix-conditioning
obstacle, but it leaves a substantial physical inverse amplification.
Replacing the selected-row chart by fixed combinations of all twenty
coefficients is immediately available and reduces that amplification.

No optical model was evaluated and no recovered case was reported by
this control. The remaining quantitative task is to bound the variation
of the physical inverse and the projected remainder derivative on an
explicit neighborhood, with rotor and arithmetic errors included. Those
bounds decide a usable convergence radius and noise allowance. A
nonzero Jacobian minor or the point constants above cannot replace them.

## 6. Cubic readout at zero source: substantially smaller point constants

A separate exact control evaluates the new cubic physical chart at the
same amplitudes, glass indices and distances, now with both source
positions zero. At zero source and beam incidence, the thirteen odd
linear/cubic coefficients depend on the eight hardware coordinates;
the even coefficients distinguish each axis's source and beam direction.
This parity gives the exact 40-by-12 cubic-jet Jacobian from the audited
rank control, without numerical optical differentiation.

At the degree-four DFT projection witness, expanding tensor Chebyshev
polynomials gives these conservative coefficient noise caps per axis:

```
constant: 25; each linear: 16; each quadratic: 36; each cubic: 8.
```

`experiments/cubic_jet_sensitivity_control.py` checks that transformation
exactly and certifies the same minimax primal/dual problem. At epsilon
one its bounds are approximately

```
glass n1:       116.960037,
glass n2:       159.604094,
glass n3:       486.987851,
distance d:  48,362.780242,
gap g:       27,826.265939.
```

The forty-row cubic distance constant is about 150 times smaller than
the earlier twenty-row quadratic constant. This comparison uses two
different source settings and two different readouts. It is evidence
that the cubic physical chart merits implementation, not a population
improvement factor or a bound on arbitrary nonzero-source cubic charts.
Every cubic bracket has relative gap below `5e-13`. Exact vectors and
Jacobian are saved in `cubic_sensitivity.json` in the same result folder.

There is a corresponding noise cost when shrinking the wedges. The
cubic distance gains at epsilon `1,1/2,1/4` are about
`48362.78`, `380624.78`, and `3032443.28`, respectively. A fixed exact
left inverse gives the all-epsilon upper bound

```
gamma_d,cubic(epsilon) <= 1047/epsilon + 47317/epsilon^3.
```

A certified dual direction in the kernel of all lower-degree rows gives

```
gamma_d,cubic(epsilon) > 47316/epsilon^3.
```

Thus the higher-order readout has better point constants at this witness
and a worse asymptotic noise exponent. Together with the improved
noiseless correction factor, these exact bounds make choosing and
certifying a finite working amplitude range essential. As throughout
this note, the lower bound concerns the independent-coefficient-box
tangent experiment; it is not a physical native-record impossibility
result.
