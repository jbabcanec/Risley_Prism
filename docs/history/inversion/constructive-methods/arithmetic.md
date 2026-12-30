> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CONSTRUCTIVE_ARITHMETIC_2026_09_22.md)

# Finite validated arithmetic for the constructive stages

September 22, 2026. These bounds concern execution of the specified local
algorithms. Their physical families, rotor charts and convergence margins are
separate certified inputs. No optical observation record was evaluated. The
controls use exact identities, polynomial designs, three algebraic exponentials,
and interval operation envelopes over the entire allowed physical box.

## 1. An executable arithmetic model

`risley_lattice/validated_arithmetic.py` represents an interval by two arbitrary
precision integers, in units `q=2^-b`. Addition is exact. Multiplication and
reciprocal round their two endpoints outward by exact integer division. Square
root uses integer `isqrt` and an exact comparison to round the upper endpoint.
There is no floating-point or library-transcendental assumption in these kernels.

Machin's formula encloses pi by rational alternating arctangent series. Each
omitted term is at most `q/128`; final dyadic pi width is at most `3q`. An exact
rational number of turns is reduced to `[-1/2,1/2]` before multiplication by pi.
The sine/cosine recurrence uses decreasing factorial terms. A fixed term count,
computed from `4^k/k!`, makes each Taylor remainder at most q. No polynomial
coefficient is prematurely rounded to zero before multiplication by large powers.

The physical iteration stores its parameter points as dyadic endpoints. A
preseed evaluated at 192 bits is also returned as dyadic endpoints, and embeds
exactly in the later 384-bit grid. Observations, rotor coordinates and constants
supplied as rational numbers are enclosed when imported. Binary64 constants
denote their exact binary values. Unknown input uncertainty remains in the
separate data/model/rotor budget.

## 2. Uniform width propagation

`WidthNumber` stores a rigorous interval X for an exact node value and a bound w
on the width of its computed point interval, uniformly over all admissible
inputs. Because that interval contains the exact value, its endpoints lie in
`X+[-w,w]`. Each operation applies a mean-value bound on that enlarged domain:

```
w(a+b) <= wa+wb,
w(ab) <= (max|Xa|+wa) wb + (max|Xb|+wb) wa + 2q,
w(1/a) <= wa/(min|Xa|-wa)^2 + 2q,
w(sqrt(a)) <= wa/[2 sqrt(min Xa-wa)] + 2q.
```

All these expressions are evaluated using exact rational bounds, rounded upward
to the q grid. Required lower margins are checked before division and square
root. The domain enclosures themselves use integer dyadic arithmetic. This
proves widths for every point of the supplied box; checking a few numerical
points is not substituted for a uniform argument.

The same algebraic physical recurrence is used by the callable interval
evaluator and the width propagation. A degree-four formal series over this
algebra supplies the polynomial term. Subtracting it from the full physical
expression has width at most the sum of the two widths, so cancellation is not
assumed accurate in relative terms. At 192 bits the broad-box remainder
evaluation width is below `1.336e-54` at epsilon=1/16 and below `7.10e-55` at
epsilon=2^-20. The 384-bit bounds are recomputed in the rotor control.

## 3. Finite physical projection and correction

Use the two 200-by-35 unnormalized tensor-Chebyshev designs. At the declared
speed radius r0, a safe lower singular bound for each design divided by
sqrt(200) is

```
gamma = (1-522 r0)/3.
```

The factor 3 safely exceeds the maximum column-normalization factor sqrt(8).
If every interval design entry has width wE, the midpoint design perturbation
has operator norm at most `deltaA=6wE`, since sqrt(35)<6. Let delta_b bound the
residual-vector arithmetic error in normalized RMS and Y bound its exact RMS.
When deltaA<=gamma/2, exact rational least squares on the midpoint matrix gives

```
||d_hat-d||_2 <= 2 delta_b/gamma + 6 deltaA Y/gamma^2.
```

For completeness, write B=A+Delta and r=b-A d. Since A*r=0,

```
(B*B)(d_hat-d)=B*(delta_b-Delta d)+Delta* r.
```

Use ||d||<=Y/gamma, ||r||<=Y and sigma_min(B)>=gamma/2. This proves the
displayed inequality without a numerical linear-solver assumption.

The midpoint normal equations are solved using exact rational elimination.
Chebyshev-to-Taylor conversion, the powers of the fixed epsilon, and the saved
binary preconditioner C are also exact rational operations. Only the final
parameter is rounded to a dyadic endpoint, at cost at most q per coordinate.
The uniform certificate sums these errors and divides by the certified box
radii to obtain the weighted update-error bound.

At 128 fractional bits, r0=1/2000, and the broad distance-radius-0.1 box, the
weighted update arithmetic bounds are below `2.491e-22`, `1.531e-18`, and
`4.943e-17` for epsilon=1/16, 1/1024 and 1/4096 respectively. A 96-bit example
at epsilon=1/4096 does not meet the chosen `1e-7` target and is retained as a
negative threshold control. The final epsilon=2^-24 case is separately
certified at 384 bits in the result file.

## 4. Algebraic preseed execution

The certified coefficient tube is the normal-family coefficient enclosure
PLUS the independently bounded coefficient perturbation. The root interval
includes the saved margin for approximate roots. No smaller point neighborhood
is substituted in this arithmetic proof.

The quintic has exact rational coefficients after its input ratios are formed.
Its derivative is checked by interval formal differentiation on the fixed
interval `[1599/1000,1601/1000]`. Exact rational bisection then uses exact signs.
After 64 steps the midpoint-root error is at most

```
(1/500) * 2^-65 < 5.422e-23.
```

The explicit readout is evaluated with dyadic square roots/divisions. At 192
bits the elementary readout widths are below `2e-51` on the selected family.
Adding the independently certified sensitivity to root-argument error gives
combined hardware execution error below `6.026e-21`. Each returned value is a
192-bit dyadic endpoint. The fixed declared epsilon may be used to normalize
coefficients; it is a prior-class coordinate, not an unavailable true parameter.
Equivalently, the unscaled readout has the same indices/distances and returns
epsilon times the normalized wedge coordinates.

## 5. Rotor arithmetic with explicit conditioning contracts

`rotor_validated_arithmetic.py` supplies exact complex rational Hankel solves,
full variable-projection Gauss-Newton algebra, monic cubic Newton iteration,
and validated small-chart phase evaluation. Its norm assumptions are established
by the separate rotor entry/refinement proof, not by this arithmetic module:

* Exact demeaning is performed before dividing data by epsilon. The normalized
  centered data RMS is at most 32 (the source result gives 20).
* The normalized 129-column Fourier design has norm at most 2 and minimum
  singular value at least 0.99478. Each frequency derivative has norm at most
  512, and the full real three-column residual Jacobian has minimum singular
  value at least 1 in the certified frequency neighborhood.
* The normalized Prony Hankel inverse has norm at most 1. Root separation is
  at least 1.5, moduli at most 1.1, and the two nonconstant cubic coefficients
  have magnitude at most 4. The fixed alias-window witness lies within .0009
  of the selected root. The actual certified neighborhood is much smaller.
* The selected normalized fundamental amplitude is at least 3.999 and its
  correctly signed original phase is within +/-17 degrees.

Exact demeaning leaves the projected residual and projector derivative action
unchanged because the constant column belongs to every design. Using raw data
divided by epsilon without removing an arbitrary source DC would not justify
the stated normalized-data bound.

Let w be the proved interval trig width and h the supplied pointwise record
arithmetic error, including any computed remainder subtraction. Set

```
rho = 2^20 max(w, q/epsilon, h/epsilon),       rho <= 2^-60.
```

This dominates complex-component, sample-normalization and derivative-entry
error conversions: sqrt(129)<12, the derivative multipliers have magnitude at
most 160, and exact mean inner products introduce no rounding. In particular,
all errors in A, A_j and b are bounded by rho in the relevant normalized norms.

Put S=(A*A)^-1, c=S A*b and r=b-Ac. Exact rational solves on the perturbed
inputs satisfy the following bounds, each verified by rational inequalities
in the control:

```
||delta S|| <= 40 rho,       ||delta c|| <= 2^12 rho,
||delta r|| <= 2^14 rho,     ||delta J|| <= 2^31 rho.
```

For r=(I-P)y the full Jacobian is

```
J_j = -Q A_j c - A^{dagger*} A_j* r
    = -A_j c + A S(A* A_j c - A_j* r).
```

The mean inner-product normalization is understood. Both terms in the first
line have negative signs. Orthogonal-projector and pseudoinverse bounds give
||J||<2^19. Therefore

```
||delta(J*J)|| <= 2^52 rho,
||delta((J*J)^-1)|| <= 2^53 rho,
frequency-step arithmetic error <= 2^78 rho + 2q.
```

This is deliberately conservative. All complex matrix calculations and the
three-dimensional real normal solve are exact rational; final frequency
rounding contributes at most sqrt(3)q<2q.

For Prony, the corresponding coefficient perturbation is at most 128rho.
Rouche's inequality on disks of radius sixteen times that bound isolates the
computed roots. The slightly expanded computed-polynomial bounds still give
|p'|>2 and |p''|<21 on radius-.001 root disks. Six exact-rational Newton steps,
each rounded once dyadically, obey

```
e_next <= 6 e^2 + 2q,        e_0 <= .001.
```

Phase evaluation uses a rigorously bounded alternating arctangent series on
|tan phase|<=1/2. Original-time extraction restores both the centered-time
phase and any explicitly supplied Fourier-column gauge. The composed
algorithm uses zero Fourier gauge. The radian interval is divided by a
validated `2*pi` interval and an endpoint is stored as rational turns. Native
degrees are then exactly `360*turns`; a cached midpoint gauge is formed by
exact rational addition of `N*199/40`. A safe radian-equivalent bound covering
this entire conversion is `2^13 rho + 256w + 4w_atan + 256q`.

At epsilon=2^-24 and 384 bits, including the proved arithmetic width of the
computed physical remainder, the frequency-step arithmetic bound is below
`6.012e-76` and the phase-readout bound below `1.630e-95` radians. These satisfy
the requested `1e-52`/`1e-50` execution budgets. Conditioning margins, rotor
data-error bounds and the number of nonlinear refinement iterations remain
separate mathematical inputs to this implication.

## 6. Controls and scope

Run `python experiments/constructive_arithmetic_control.py`. The output is
`experiments/results/constructive_tolerances_2026_09_22/arithmetic.json`.
It retains exact rational bounds and decimal display values. Controls include
primitive enclosure identities, trig identities, a 200-by-35 nonoptical
polynomial fit/correction, reciprocal/square-root formal series, a pure
three-exponential Prony fixture, and exact full-VarPro derivative/normal-equation
checks. Uniform physical/remainder width controls traverse interval domains,
not observed optical arrays.

This closes finite arithmetic allowances for these specified kernels once
their declared conditioning and chart obligations are supplied. It does not
retroactively certify the floating NumPy/SciPy prototype, validate actual
optical observations, or establish the runtime of the exact rational solver.
Exact rational elimination has finite integer complexity at these fixed matrix
sizes; a faster implementation would need a matching error certificate.
