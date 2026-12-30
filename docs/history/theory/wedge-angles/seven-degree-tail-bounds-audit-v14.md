> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_TAIL_BOUNDS_INDEPENDENT_AUDIT_V14_2026_09_27.md)

# Independent review of the seven-degree spectral remainder results

No optical state, record or parameter-box evaluation is used. The original
one-active-last-wedge subfamily is derived symbolically: normal incidence
leaves the first two zero wedges flat, and the last deflection is
arcsin(n*s)-arcsin(s). The outgoing source multiplier is even in s. The
position's odd part is therefore d*tan(arcsin(n*s)-arcsin(s)). All odd
Taylor coefficients are positive for n>1, from the positive arcsine
difference and tangent series. The native seven-degree range lies strictly
inside their convergence domain, permitting the finite functional to
interchange with the series. No source position is fixed by this parity.

Independent formal composition verifies both fifth and seventh coefficients.
The fifth coefficient at13/10 is177399/800000. The elementary sine lower
bound1/9 implies the exact finite200 lower bound19711/1679616000>1e-5.
For the high-index/distance seventh-order subfamily, a separate rational
Machin enclosure proves sin7degrees>609/5000 and confirms the stated
1/190000 sup and1/200000 full200 RMS thresholds.

The sampling proof is a finite-group identity. At speed10/r Hz, phase zero
and samples k/20, the phase is pi*k/r. On a multiple of2r samples the
alternating normalized functional retains exactly characters congruent
to r modulo2r. Its value on cos(theta)^j is

    2^(-j) sum_{0<=k<=j, j-2k = r mod2r} binomial(j,k).

This vanishes for every even j and every lower-degree character; its first
odd value is2^(1-r), and every subsequent value is nonnegative. Use r=5
with all200 samples, or r=7 with the first196. The total variation is one
and squared l2 norm is1/M. Consequently the degree-four bound applies
directly to both sup and per-axis RMS error on the actual200-sample grid.
For degree six the full-record RMS conversion is sqrt(196/200).

The three rotor speeds are equal in this subfamily. Thus every total-order
K polynomial at those SAME generators restricts to a temporal degree-K
polynomial. This is a valid counterexample to a uniform approximation
claim on the native domain, which retains collisions and zero wedges.
It does not prohibit other frequency dictionaries, arbitrary finite-sample
interpolants, richer approximations, or exact-model inversion. The
degree-six lower bound is below1e-5 and does not refute that target.

The generator-conditioned energy inequality follows by integrating
t^2<=(m+L)t-mL against the nonnegative sin-squared/cos-squared weights.
The paired generator is the corresponding weighted mean times the wedge
amplitude. Removing its squared magnitude leaves exactly
(g-m*a)*(L*a-g). Independent scalar fixtures verify this factorization
and its nonnegative variance interpretation. Summing indices removes each
generator once; balancing three integer coordinates gives the stated
minimum tail energy weight. These are torus L2 statements and cannot be
silently substituted for a finite-record RMS upper bound.

No substantive defect was found in the coefficient, finite-record and
energy results that change the spectral approximation strategy.
