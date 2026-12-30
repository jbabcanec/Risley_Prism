> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FIFTEEN_DEGREE_SCOPE_2026_09_23.md)

# The fifteen-degree target and its physical domain

The user now requires a wedge range of **at least 15 degrees**. The two
families below demonstrate whole 15-degree transmission domains; they do
not replace that requested broad target with a narrower inverse problem.
No 15-degree inversion, contraction, numerical execution, or full-record
compatibility guarantee is established here.

The saved control is `experiments/fifteen_degree_branch_control.py`; its
exact rational report is
`experiments/results/constructive_turbo_2026_09_23/fifteen_degree_branch.json`.
It propagates only three scalar angular envelope inequalities. It does
not form sample times, coordinates, optical observation arrays, or inverse
recovery instances. The completed five-degree kernels and reports remain
unchanged.

## Why the full independent old box cannot uniformly transmit

The existing checked configuration with all three wedge angles 10 degrees,
initial beam 25 degrees, and all three indices at the native upper endpoint
has transmitted first and second prisms but third-face `q>1.047750`.
Total internal reflection occurs before the outgoing third air ray exists.
This configuration is already inside the requested `|ax_i|<=15 degrees`
box. Zero phases make the alignment occur at the first native time,
independently of the speeds. Changing distance, gaps, or sources cannot
remove that directional obstruction.

The new control imports the existing exact obstruction and binds its
report hash; it does not rerun an optical case. The index upper endpoint
is preserved literally as the native binary value
`Fraction(1.8)=8106479329266893/4503599627370496`, rather than silently
replacing it by `9/5`. The lower endpoint is `13/10`.

This disproves a uniform transmission claim on the entire independent
15-degree box. It does **not** disprove reconstruction of one compatible
system for physically valid observed records, and it is not a global
uniqueness assertion.

## Two complete fifteen-degree direction families

All three wedge magnitudes may independently range through +/-15 degrees
in each family:

- All three indices independently range from `13/10` through the exact
  native upper endpoint `Fraction(1.8)`, and both initial beam angles
  independently range through +/-4 degrees. The uniform exit TIR margin
  `1-q^2` is greater than `0.05443659`.
- All three indices independently range from `13/10` through `27/20`
  (1.35), and both initial beam angles independently range through +/-25
  degrees. The uniform exit TIR margin is greater than `0.08973709`.

Both results are complete symmetric effective-state cube bounds, including
zero and negative wedges and arbitrary rotor speeds and phases. Geometry
and source positions do not enter these direction equations, so their
native distance and gap ranges impose no additional restriction on this
direction statement. This does not assert a separate aperture, positional
intersection, inverse-conditioning, or noise guarantee.

The exact model traces the X and Y axes separately. Its projected face
sines have the form `sin(ax_i)*cos(theta_i)` and
`sin(ax_i)*sin(theta_i)`; each has absolute value at most `sin(15 degrees)`.
The proof encloses the entire independent face-sine cube. It therefore
applies to both axes simultaneously, including their shared wedges,
indices, and rotor phases, with independent initial beam choices in the
declared intervals. It does not require the two axes' rotor states to be
independent or require a special rotor schedule.

## Exact envelope argument

For incoming air sine a, effective face sine s, and index n, write

`c=sqrt(1-s^2)`, `B=sqrt(n^2-a^2)`,
`q=a*c+B*s`, `T=B*c-a*s`, `R=sqrt(1-q^2)`.

The report uses a rational outward upper endpoint for `sin(15 degrees)`
and the declared beam sine. At each stage, before invoking monotonicity,
it verifies the whole-rectangle lower bound

`T >= sqrt(n_min^2-a_max^2)*c_min-a_max*s_max > 0`.

Then `q_a=T/B>0`, `q_s=T/c>0`, and `q_n=n*s/B`. On the symmetric domain
the largest absolute q is attained at the positive aligned a, s, and
upper index. Its exact interval upper bound is less than one, proving
transmission throughout the rectangle.

The outgoing angle is `psi=asin(q)-asin(s)`. Its a and s derivatives are
`T/(B*R)>0` and `(T/R-1)/c>0`; the latter uses
`T^2-R^2=n^2-1>0`. Its index derivative has the sign of s. The same aligned
corner bounds its absolute value. The corner is forward, and its angle is
less than pi/2, so the whole rectangle is forward. The rationalized sine
update `a_out=a+s*(n^2-1)/(T+R)` supplies the next stage's envelope.
Odd reflection supplies the negative endpoint. Three applications close
the induction for all three prisms. The report retains every exact input
endpoint, internal-normal bound, q interval, outgoing sine bound, and
forward vertical-square margin.

## Remaining proof obligation

The broad 15-degree recovery target should be stated on a transmitted,
forward physical-margin class, with explicit positive bounds on the
required interfaces for the observation record or a stronger declared
state domain. Such a class can include 15-degree hardware without
pretending that TIR configurations have valid transmitted observations.

That admissible wedge domain need not be rectangular. Establishing a
positive derivative/source profile and a feasible constructive inverse
there requires a new proof. The five-degree rectangle projection,
contraction, execution allowances, and noise bounds do not transfer
automatically. The seven outer hardware variables and rotor selection
remain unresolved by these direction calculations.
