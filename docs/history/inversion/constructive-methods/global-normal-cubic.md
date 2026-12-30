> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_NORMAL_CUBIC_2026_09_22.md)

# A global normal-incidence hardware inverse from a monotone cubic

This removes a local branch assumption from the physical coefficient
inverse. For normal beam incidence, three nonzero signed wedges and the
original glass/distance/gap priors, the exact odd cubic coefficients determine
all eight hardware coordinates by one **globally monotone scalar cubic**
and explicit formulas. No nearby hardware center is required. Source
offsets may be unknown, zero or nonzero.

This is an exact-coefficient theorem. A polynomial fitted to the moving
record is not automatically that exact Taylor jet. Unknown beam incidence,
finite-record coefficient errors, physical transmission along the scan and
whole-record compatibility remain separate obligations.

## The mixed-coefficient invariant

Use the coefficient notation of
[the earlier cubic inverse](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CUBIC_CONSTRUCTIVE_INVERSE_2026_09_22.md):
`l_i` multiplies `u_i`, and `c_abc` multiplies `u1^a u2^b u3^c` directly.
There are no hidden factorials. Let

`D = c102*l2 - c012*l1`,

`H = c201*l2^2 + c021*l1^2 - c111*l1*l2`.

The new invariant is

`rho = c003*H/D^2 = 3*(n3^3+1)/(n3*(3*n3+1)^2)`.

The wedge sizes, the other two glass indices, distance, gap and source
offset have all cancelled. This identity holds for every normal hardware
tuple in the domain, not just a reference point.

To verify it, put `B_i=A_i*(n_i-1)` and

`L1=d+2g+3/n2+3/n3`, `L2=d+g+3/n3`, `L3=d`.

In addition to the previously proved pure and mixed cubic formulas, the
normal Snell recurrence gives

`c201 = B1^2*B3*[3d(n3+1)-2L1]/(2n3)`,

`c111 = B1*B2*B3*[3d(n3+1)-L1-L2]/n3`.

The factors of the two measured combinations are

`D = -A1*A2*A3^2*d*(n1-1)*(n2-1)*(n3-1)*(3n3+1)*(g+3/n2)/2`,

`H = 3*A1^2*A2^2*A3*d*(n1-1)^2*(n2-1)^2*(n3-1)*(n3+1)*(g+3/n2)^2/(2n3)`.

Thus D is nonzero whenever the wedges are nonzero and the original positive
glass/distance/gap conditions hold. Signed wedges are permitted.

## One root on the entire native glass interval

The derivative of the invariant is

`rho'(n)=3*(2n^3-9n-1)/(n^2*(3n+1)^3)`.

On `[13/10,9/5]`, the numerator factor `2n^3-9n-1` is increasing and still
negative at its upper endpoint. Therefore rho is strictly decreasing on
the whole original glass prior. More quantitatively,

`|rho'(n)| >= 4325/221184`,

so its inverse has Lipschitz constant at most `221184/4325`, about51.14,
with respect to error in this invariant. This is not a bound from scan
noise to index error: forming rho can be sensitive to coefficient error.

The index solves

`rho*n*(3n+1)^2 - 3*(n^3+1) = 0`.

There is exactly one root in the native glass interval when rho lies in
`[427/1536,9591/31213]`, and none otherwise. Exact rational bisection uses
this fixed global interval; it needs no root selection, initial index
estimate or local quintic derivative hypothesis.

Once n3 is found, the earlier explicit formulas reconstruct d,g,n2,n1
and the three signed wedge sines. They use their original priors throughout:
glasses `[1.3,1.8]`, distance `[50,200]`, gap `[2,15]`. Hence the exact normal
odd cubic coefficient map has a smooth left inverse wherever the three
wedges are nonzero, and its eight-column hardware Jacobian has rank8.

At centered source and normal beam, the two even source/beam blocks have
determinant

`det d(constant,q33)/d(source,sin(beam)) = A3^2*d*(n3-1)*(3n3+1)/2 > 0`.

Parity separates them from the odd hardware block. The full two-axis
cubic-jet Jacobian therefore has rank12 throughout that hardware family.
This is coefficient identifiability; it is not a global finite-scan
uniqueness theorem or a quantitative basin for arbitrary beam angles.

## Why the extra mixed coefficients matter

The earlier selected pair of ratios `(U/S,V/S)` has an actual fold within
the original hardware prior. At `n3=7/4`, its two-dimensional Jacobian
vanishes when

`r=L2/d=(1865-sqrt(754609))/784`, approximately1.27081335.

Taking d=50 gives a gap strictly between11 and13, within the original prior.
The full coefficient map does not lose rank there. The new invariant uses
the previously omitted mixed information to remove this coordinate failure.
This is a concrete reason to replace the selected local quintic chart.

## Validated implementation and controls

`risley_lattice/global_normal_cubic.py` accepts exact coefficient values or
intervals, forms the invariant using outward dyadic integer arithmetic,
encloses its unique global root and propagates the hardware formulas.
Every compatible normal hardware tuple is enclosed. For arbitrary interval
inputs, a nonempty returned box does not establish existence; unused
coefficient consistency and optical compatibility still need checks.

`python experiments/global_normal_cubic_control.py` verifies the identities
symbolically against the independent cubic Snell recurrence and the even
determinant against the beam-derivative recurrence. Five exact coefficient
controls cover signed wedges, original hardware-prior endpoints and a weak
nonzero wedge. All true coordinates lie in the computed enclosures.

At the reference coefficient tuple, independent coefficient intervals of
halfwidth1e-12 give maximum hardware interval width below0.000669. This is
a coefficient-control result, not a measurement-noise specification or a
population success rate. Evidence is saved in
`experiments/results/constructive_turbo_2026_09_22/global_normal_cubic.json`.
No optical record, fitted scan or recovery campaign was evaluated.
