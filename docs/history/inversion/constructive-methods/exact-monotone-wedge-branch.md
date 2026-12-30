> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md)

# Transmission is safe on the five-degree cube; ten degrees needs a physical subfamily

The full symmetric effective-wedge cube `|Xi|<=7/80` contains every native
wedge angle of magnitude at most five degrees. Throughout the original
glass and beam priors, its three air/glass/air direction transfers remain
on a transmitted forward branch. This is a physical branch result, not an
inverse or a contraction theorem.

The proof uses three scalar angular envelopes. It does not evaluate
positions, native times, sample arrays, or an optical recovery instance.
Implementation and exact interval output are
`experiments/exact_monotone_wedge_branch_control.py` and
`constructive_turbo_2026_09_22/exact_monotone_wedge_branch.json`.

For incoming air sine a, glass index n and effective tilt alpha, define

`q=a cos(alpha)+sqrt(n^2-a^2) sin(alpha)`,

`T=sqrt(n^2-a^2) cos(alpha)-a sin(alpha)`.

On a symmetric input range `|a|<=a_bar`, `|alpha|<=alpha_bar`, the lower
bound

`T>=sqrt(n_min^2-a_bar^2) cos(alpha_bar)-a_bar sin(alpha_bar)>0`

is checked first. Then q increases with a and alpha: its derivatives are
`T/sqrt(n^2-a^2)` and T. At positive alpha its derivative in n is
`n sin(alpha)/sqrt(n^2-a^2)>=0`. Odd reflection gives the symmetric lower
bound. Thus the largest absolute q is attained at the aligned positive
input, tilt, and glass endpoints.

If this endpoint q is below one, the outgoing air angle is
`psi=asin(q)-alpha`. Its derivatives in a and alpha are respectively
`T/[sqrt(n^2-a^2)*sqrt(1-q^2)]` and `T/sqrt(1-q^2)-1`, both positive.
The latter follows from `T^2-(1-q^2)=n^2-1>0`. At positive alpha the index
derivative is nonnegative. Therefore the aligned endpoint also bounds
the outgoing absolute angle. Its value is below pi/2, so the forward
outgoing vertical component is positive throughout the box. This closes
the induction to the next prism without assuming a true optical trace.

For `|Xi|<=7/80`, `|beam angle|<=25 degrees`, and the full index prior up
to the literal native upper endpoint 1.8, the three endpoint q bounds are
below `.574095`, `.649626`, and `.727466`. The smallest uniform exit TIR
margin `1-q^2` is above `.470793`. The final outgoing direction sine is
below `.664639`. The universal internal-normal lower bounds also remain
positive. Glass vertical, face cosine, propagation denominator and source
multiplier positivity then follow from the same formulas.

Consequently a failure of a sufficient gain-window contraction bound at
five degrees cannot be blamed on an inherent TIR failure of this entire
physical direction cube. It may be interval looseness or an insufficient
inverse criterion; this calculation does not distinguish those two.

The full ten-degree cube is different. At the admissible aligned native
angle choice `beam=25 degrees`, all three wedges `10 degrees`, and all
indices at their upper endpoint, the first two transfers are transmitted
but the third q is above `1.047750`. Thus total internal reflection occurs
before an outgoing third air ray exists. With zero rotor phases these
aligned effective tilts already occur at the first native sample,
independently of the rotation speeds. This is a symbolic physical
counterexample to claiming transmission for the entire ten-degree cube.

It does not rule out ten-degree reconstruction on a physical-margin-defined
subfamily, or at smaller incidence/index combinations. It also does not
prove a failure of compatible-candidate recovery on the physically
admissible part. No new restriction on that admissible target is inferred.
