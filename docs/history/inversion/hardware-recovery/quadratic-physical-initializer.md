> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/QUADRATIC_PHYSICAL_INITIALIZER_2026_09_22.md)

# An explicit physical inverse of the normal-incidence quadratic jet

Date: 2026-09-22. Constructive initialization is the immediate objective;
global uniqueness for the original moving record is deferred. This note
supplies an exact algebraic inverse of a low-order *physical* coefficient
map. It does not identify a finite-record polynomial least-squares fit with
that Taylor map, and it does not report an optical recovery experiment.

## 1. Scope and notation

Consider one axis of the canonical three-prism model. The incident beam
angle in this axis is zero. The other axis may have a different incident
angle: the canonical model traces the axes separately. Let the source
position in the selected axis be `p != 0`, all three signed wedge
amplitudes `A_i = sin(ax_i)` be nonzero, the physical glass indices satisfy
`1 < n_i < 2`, and the workpiece distance and gap be positive. The original
glass prior `[1.3,1.8]` lies inside this range. There is no requirement that
the glass indices differ.

Prism labels below mean their actual order along the optical chain. A
blind spectral initializer must retain possible physical orders; a
permutation of prism blocks is not an optical symmetry. Speeds and rotor
phases are not recovered by the algebra in this note. For proposed rotor
coordinates `u_i`, the actual effective tilt sine is `s_i=A_i u_i`.

Write the center Taylor polynomial through degree two as

```
X(u) = p + sum_i l_i u_i
         + sum_i q_ii u_i^2 + sum_{i<j} q_ij u_i u_j + O(||u||^3).
```

Here `q_ii` is the polynomial coefficient, one half of the corresponding
second derivative. There is no factor of two in `q_ij`.

Define `c_i=n_i-1`, `B_i=A_i c_i` and the positive lever arms

```
L_3 = d,
L_2 = d + g + 3/n_3,
L_1 = d + 2g + 3/n_2 + 3/n_3.
```

The exact quadratic identities are

```
l_i  = B_i L_i,
q_ii = -p A_i^2 c_i,
q_ij = -p B_i B_j/n_j,             i<j.                 (1)
```

These identities appeared as derivatives in the earlier identifiability
note. The explicit inverse below shows that the mixed *quadratic* terms
already suffice on this stratum; cubic or quintic coefficients are not
needed here.

## 2. Direct derivation from the optical chain

At a prism entry let `x` be the ray position at the flat entry plane and
let `theta` be the incoming air angle. Let `t_g` be the internal glass
slope, `t_o` the outgoing air slope, and `m=tan(phi)` the exit-face slope.
The exact intersection and propagation equations to the following flat
plane a nominal distance `ell` beyond the exit are

```
e = (x + 3 t_g)/(1-m t_g),
x_next = e(1-m t_o) + ell t_o.                         (2)
```

Here `ell=g` at the first two prisms and `ell=d` at the last prism.
Snell's law near the flat, normally incident state gives

```
t_g = theta/n + O(3),
t_o = theta + (n-1)s + O(3),
m   = s + O(3).
```

There are no degree-two angular terms: simultaneous reversal of the
incoming angle and exit tilt reverses the outgoing angle. The incoming
first-order air angle at prism `j` is therefore
`theta_j = sum_{i<j} c_i s_i + O(3)`.

Expanding (2) through degree two gives

```
x_next = x + 3 theta/n + ell(theta+c s)
           -p [c s^2 + (c/n) s theta] + O(3).          (3)
```

The value multiplying the degree-two bracket is the zeroth-order
position `p`; upstream first-order position terms enter only at degree
three. Summing the contributions of (3) through all three prisms gives

```
X(s) = p + sum_i c_i L_i s_i
       -p sum_i c_i s_i^2
       -p sum_{i<j} (c_i c_j/n_j) s_i s_j + O(3).
```

Substituting `s_i=A_i u_i` proves (1), including the denominator belonging
to the downstream prism and every sign.

## 3. Glass indices from the six quadratic coefficients alone

All occurrences of `p` cancel from the following formulas. Set

```
rho = q_12 q_23 / (q_13 q_22).
```

By (1), `rho=c_2/n_2`, so

```
n_2 = 1/(1-rho).                                      (4)
```

Next,

```
n_1 = 1 + q_12^2 n_2^2/[q_11 q_22 (n_2-1)].           (5)
```

Finally, define

```
R = q_22 q_33 (n_2-1)/q_23^2 = n_3^2/(n_3-1).
```

The physical `n_3` is the smaller root of
`n_3^2-R n_3+R=0`. An equivalent cancellation-resistant formula is

```
n_3 = 2/[1+sqrt(1-4/R)].                              (6)
```

On `1<n_3<2`, the map `n -> n^2/(n-1)` is strictly decreasing, since its
derivative is `n(n-2)/(n-1)^2<0`. The second quadratic root is
`n_3/(n_3-1)>2`, outside this declared class. Thus the root choice is
unambiguous. The discriminant is positive throughout the original glass
prior and does not approach the repeated root at `n=2`.

Consequently the six quadratic coefficients alone identify all three
glass indices on this stratum, independently of source offset magnitude,
workpiece distance, gap and signed wedge amplitudes.

## 4. Signed wedges, geometry and source position

The constant Taylor coefficient gives `p`. Once (4)-(6) give the indices,
recover

```
A_i = sign(l_i) sqrt[-q_ii/(p(n_i-1))],
B_i = A_i(n_i-1),
L_i = l_i/B_i,
d   = L_3,
g   = L_2-L_3-3/n_3.                                 (7)
```

The sign formula follows from `L_i>0`; no unsigned-wedge convention has
been imposed. It remains correct for negative `p` because
`-q_ii/[p(n_i-1)]=A_i^2>0`.

The remaining exact consistency identity is

```
L_1-2L_2+L_3 = 3/n_2-3/n_3.                          (8)
```

For candidate coefficients, all original identities (1), positive
geometry, glass and wedge priors, and (8) should be checked. A wrong
rotor order need not be rejected by (8) alone. Enumerating possible orders
and testing complete physical predictions remains necessary in a blind
implementation. These formulas are a proposal generator, not a license
to clip inconsistent coefficients into the physical prior.

Thus one axis's exact quadratic jet identifies nine physical quantities:
three signed wedge amplitudes, three glasses, two distances and its
source position. Its beam angle is the declared zero-angle assumption.
The other axis's beam angle and source position remain unknown and must
be estimated from that axis's actual observations. A full18 completion
must release both beam angles as well as every other physical coordinate.

## 5. Why this is a constructive opening, and its limits

The index formulas eliminate the large distance and beam-position
nuisances *before* attempting a physical fit. They also identify the
glass/wedge separation in degree two, instead of trying to infer it from
weak higher-order shape coefficients. This is an explicit
inverse, rather than an instruction to solve another unconstrained
nonlinear coefficient system.

However, its inputs are exact center Taylor coefficients. The original
experiment supplies 200 positions along three moving rotor coordinates,
not values of `X(u)` on a freely chosen cube. A polynomial fitted at
those 200 sites is a discrete projection. Higher optical orders can
project into its constant, linear and quadratic coefficients. Finite
record frequency collisions and near collisions can make that
projection ill-conditioned. Neither a small fitted residual nor an
overdetermined design identifies the fitted coefficients with the jet.

For a practical initializer one may use the native record to propose
these coefficients, enumerate compatible glass/wedge/order branches,
then test and refine all eighteen variables in the exact physical
forward model. The quality of that proposal on arbitrary full-prior data
has not been proved or numerically measured here. The separate
[constructive moving-scan note](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_MOVING_SCAN_2026_09_22.md)
develops candidate-dependent correction of the exact physical projection
error and a conditional small-wedge convergence theorem.

The theorem's exclusions are explicit:

* If `p=0` on the selected normal axis, all six quadratic coefficients
  vanish. A zero-offset normal response requires odd coefficients or
  another source of information; these formulas cannot be continued by
  dividing tiny or zero numbers.
* A zero wedge makes some mixed coefficients vanish, so this inverse is
  not a recovery theorem for that stratum.
* Nonzero incident angle changes the coefficient identities. Normal
  incidence can be an initialization hypothesis, but it is not a known
  fact about arbitrary data. All beam coordinates remain free in final
  physical completion. No full-prior small-incidence basin is claimed.
* Sensitivity worsens as the source offset or wedge amplitudes shrink.
  The formulas give no uniform native-noise or parameter-error bound.
* This is neither global uniqueness of the finite scan nor an exact
  finite-record recovery theorem. Those conclusions require additional
  arguments beyond this explicit coefficient inverse.

The degenerate `p=0` branch is a real structural loss of this quadratic
readout, not a failure of optical local identifiability in general. The
existing normal last-prism structured inverse uses odd responses and
continues through zero offset; the native-record connection is still
needed there as well.

## 6. Unknown beam incidence: an exact full-rank local extension

Normal incidence need not remain a fixed coordinate in a local
coefficient solver. Let `sigma_a=sin(beta_a)` for each axis. Consider the
twenty center quadratic coefficients from both axes as functions of the
twelve nonrotor parameters

```
(A_1,A_2,A_3,n_1,n_2,n_3,d,g,p_x,p_y,sigma_x,sigma_y).
```

The exact script
`experiments/quadratic_jet_rank_control.py` proves that the Jacobian of
this map has rank twelve at the rational point

```
A = (1/10, 1/8, -1/12),
n = (7/5, 3/2, 8/5),
d=100, g=6, p_x=2, p_y=-3, sigma_x=sigma_y=0.
```

The proof uses exact rational arithmetic. The selected twelve rows are
all ten x-axis coefficients, the y-axis constant coefficient and its
`u_1` coefficient. Their 12-by-12 determinant is `933379057` modulo the
prime `1000000007`, with all denominators invertible modulo that prime.
Thus this rational determinant is nonzero. The full rational Jacobian,
row selection and certificate residue are saved in
`experiments/results/quadratic_physical_2026_09_22/rank.json`.

The beam columns are not numerical derivatives. They follow from an
exact total-degree-three expansion in incoming sine `sigma` and the
tilt sines. With `P_1,P_3` the homogeneous parts of incoming air sine and
`X_1,X_2,X_3` the position parts at an entry plane, the initialization is

```
P_1=sigma, P_3=0,
X_0=p, X_1=6 sigma, X_2=0, X_3=3 sigma^3.
```

For each prism, with `s=A_i u_i`, `c=n-1`, and `ell=g,g,d`, the recurrence
is

```
P'_1 = P_1+c s,
P'_3 = P_3 + c P_1^2 s/(2n) + c P_1 s^2 + n c s^3/2,
tg_1 = P_1/n,
tg_3 = P_3/n + P_1^3/(2n^3),
to_1 = P'_1,
to_3 = P'_3+(P'_1)^3/2,
R_2  = s(tg_1-to_1),
X'_1 = X_1+3tg_1+ell to_1,
X'_2 = X_2+p R_2,
X'_3 = X_3+3tg_3+ell to_3+(X_1+3tg_1)R_2.
```

Differentiating in `sigma` and setting it to zero gives the beam
derivative of the full quadratic tilt jet. Independent symbolic series
checks in the script derive the outgoing-sine recurrence from the exact
unsquared Snell equation and the position recurrence from (2). Two
additional checks are

```
d(constant coefficient)/d sigma = 6+2g+d+3 sum_i 1/n_i,
d(l_i)/d sigma = -p A_i(n_i-1)/n_i.
```

Analyticity and the inverse-function theorem now give a local analytic
inverse of the selected twelve coefficients on an open neighborhood of
the stated physical point. This neighborhood includes unknown nonzero
beam incidence in both axes. The result is therefore stronger than a
normal-incidence-only rank statement: within this neighborhood all twelve
nonrotor coordinates can be recovered locally from a quadratic jet.
The size of the neighborhood and a Newton convergence radius have not
been quantified. This control does not assert global injectivity, a
uniform prior-wide inverse, or recovery from the native samples.

There is a useful compatibility with small-wedge analysis. Set
`A_i=epsilon a_i`. Every exact center coefficient of multi-degree `alpha`
is exactly `epsilon^|alpha|` times its coefficient at amplitude `a`:
the independent tilt enters only through `s_i=A_i u_i`. Consequently
dividing each jet coefficient by its corresponding power of `epsilon`
produces a physical coefficient map independent of `epsilon`, also at
nonzero incidence. The full-rank local chart above therefore survives
this normalization. A degree-three native projection with a uniform
fourth-order remainder has at most an `O(epsilon^2)` remainder after
normalizing its degree-zero through degree-two outputs. Proving and
using the corresponding correction contraction requires the design and
analytic remainder conditions stated in the moving-scan note; rank alone
is not a native-record convergence proof.
